import torch
import torch.nn as nn
import numpy as np 
import argparse
import pickle 
import os, sys
from torchvision import transforms
from data_loader import get_loader
from evaluate_captions import *
from build_vocab import Vocabulary
from torch.nn.utils.rnn import pack_padded_sequence
from model import EncoderCNN, DecoderRNN
from PIL import Image
import csv
import json
from pycocotools.coco import COCO
from data_loader import get_loader
from tqdm import tqdm

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def load_image(image_path, transform=None):
    image = Image.open(image_path).convert('RGB')
    image = image.resize([224, 224], Image.LANCZOS)
    
    if transform is not None:
        image = transform(image).unsqueeze(0)
    
    return image

def get_valid_test_ids(csv_path, coco_annotations):
    """Get test IDs that exist in both CSV and COCO annotations"""
    try:
        with open(csv_path, 'r') as f:
            reader = csv.reader(f)
            requested_ids = list(reader)

        if len(requested_ids) == 0 or len(requested_ids[0]) == 0:
            print("TestImageIds.csv is empty. Using all available image IDs from annotations.")
            return list(coco_annotations.imgs.keys())

        requested_ids = [int(i) for i in requested_ids[0]]
        print(f"Requested {len(requested_ids)} test image IDs from CSV")
        
        # Filter to only valid IDs that exist in COCO
        valid_ids = [img_id for img_id in requested_ids if img_id in coco_annotations.imgs]
        invalid_ids = [img_id for img_id in requested_ids if img_id not in coco_annotations.imgs]
        
        if invalid_ids:
            print(f"Warning: {len(invalid_ids)} image IDs not found in COCO annotations: {invalid_ids[:10]}{'...' if len(invalid_ids) > 10 else ''}")
        
        if len(valid_ids) == 0:
            print("No valid image IDs found in CSV. Using first 100 images from annotations.")
            return list(coco_annotations.imgs.keys())[:100]
            
        print(f"Using {len(valid_ids)} valid image IDs for evaluation")
        return valid_ids
        
    except FileNotFoundError:
        print("TestImageIds.csv not found. Using first 100 images from annotations.")
        return list(coco_annotations.imgs.keys())[:100]
    except ValueError as e:
        print(f"Error parsing image IDs from CSV: {e}")
        print("Using first 100 images from annotations.")
        return list(coco_annotations.imgs.keys())[:100]

def main(args):
    
    # Image preprocessing
    transform = transforms.Compose([
        transforms.ToTensor(), 
        transforms.Normalize((0.485, 0.456, 0.406), 
                             (0.229, 0.224, 0.225))])

    # Load vocabulary wrapper
    with open(args.vocab_path, 'rb') as f:
        vocab = pickle.load(f)

    # Load COCO annotations
    try:
        coco = COCO(args.caption_path)
        print(f"Loaded COCO annotations with {len(coco.imgs)} images")
    except Exception as e:
        print(f"Error loading COCO annotations: {e}")
        return
    
    # Get valid test IDs
    testIds = get_valid_test_ids('./data_csv/TestImageIds.csv', coco)
    
    # Get annotation IDs for test images
    ids = []
    valid_img_ids = []
    for img_id in testIds:
        if img_id in coco.imgToAnns and len(coco.imgToAnns[img_id]) > 0:
            for entry in coco.imgToAnns[img_id]:
                ids.append(entry['id'])
            valid_img_ids.append(img_id)
        else:
            print(f"Warning: No annotations found for image ID {img_id}")
    
    if len(ids) == 0:
        print("No valid annotation IDs found. Please check your data.")
        print("Sample available image IDs:", list(coco.imgs.keys())[:10])
        return
    
    print(f"Found {len(ids)} annotation IDs for {len(valid_img_ids)} images")
    
    # create data loader
    test_loader = get_loader(args.image_dir, args.caption_path, ids, vocab, 
                         transform, 1, shuffle=False, num_workers=0) 
    
    # Check if test_loader has data
    if len(test_loader) == 0:
        print("Test data loader is empty. Cannot proceed with evaluation.")
        return
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    
    # Build models
    encoder = EncoderCNN(args.embed_size).eval()
    decoder = DecoderRNN(args.embed_size, args.hidden_size, len(vocab), args.num_layers).eval()
    encoder = encoder.to(device)
    decoder = decoder.to(device)

    # Load the trained model parameters
    try:
        encoder.load_state_dict(torch.load(args.encoder_path, map_location=device))
        decoder.load_state_dict(torch.load(args.decoder_path, map_location=device))
        print("Models loaded successfully")
    except FileNotFoundError as e:
        print(f"Model file not found: {e}")
        return
    except Exception as e:
        print(f"Error loading model: {e}")
        return
    
    # evaluate loss
    running_loss = 0.0
    num_imgs = len(ids)
    
    print(f"Evaluating on {num_imgs} images...")
    
    with torch.no_grad():
        for i, (images, captions, lengths) in enumerate(test_loader):
            sys.stdout.write("\rEvaluating Caption: %d/%d"%(i,num_imgs))
            sys.stdout.flush()
            
            images = images.to(device)
            captions = captions.to(device)
            targets = pack_padded_sequence(captions, lengths, batch_first=True)[0]

            features = encoder(images)
            outputs = decoder(features, captions, lengths, pretrained=args.pretrained)
            loss = criterion(outputs, targets)

            running_loss += loss.item() * images.size(0)

    test_loss = running_loss/num_imgs
    print(f"\nTest Loss : {test_loss:.2f}")
    
    print("\nWriting captions to json file...")
    
    # Create results directory if it doesn't exist
    os.makedirs("./results", exist_ok=True)
    
    # write to json file - only use valid image IDs
    anns = []
    successful_captions = 0
    with torch.no_grad():
        for img_id in tqdm(valid_img_ids, desc="Generating captions"):
            try:
                # Get image filename
                img_info = coco.loadImgs(img_id)[0]
                img_path = os.path.join(args.image_dir, img_info['file_name'])
                
                # Check if image file exists
                if not os.path.exists(img_path):
                    print(f"\nWarning: Image file {img_path} not found")
                    continue
                
                # Prepare an image
                image = load_image(img_path, transform)
                image_tensor = image.to(device)

                # Generate a caption from the image
                feature = encoder(image_tensor)
                if args.stochastic:
                    sampled_ids = decoder.stochastic_sample(feature, temperature=args.temperature, pretrained=args.pretrained)
                else:
                    sampled_ids = decoder.sample(feature, pretrained=args.pretrained)
                sampled_ids = sampled_ids[0].cpu().numpy()

                # Convert word_ids to words
                sampled_caption = []
                for word_id in sampled_ids:
                    if word_id in vocab.idx2word:
                        word = vocab.idx2word[word_id]
                        sampled_caption.append(word)
                        if word == '<end>':
                            break
                    else:
                        break
                        
                # Remove <start> and <end> tokens for cleaner output
                sentence = ' '.join([word for word in sampled_caption if word not in ['<start>', '<end>']])

                # Create annotation entry
                ann = {'image_id': img_id, 'id': successful_captions, 'caption': sentence}
                anns.append(ann)
                successful_captions += 1
                
            except Exception as e:
                print(f"\nError processing image {img_id}: {e}")
                continue

    if len(anns) == 0:
        print("No captions were generated. Please check your input files and model paths.")
        return
    
    pred_annotations_file = f"./results/{args.model_name}.json"
    with open(pred_annotations_file, 'w') as f:
        json.dump(anns, f, indent=2)
    
    print(f"\nGenerated {len(anns)} captions successfully")
    print(f"Results saved to: {pred_annotations_file}")
    
    # Evaluate captions
    try:
        true_annotations_file = args.caption_path
        BLEU1, BLEU4 = evaluate_captions(true_annotations_file, pred_annotations_file)
        print(f"\n=== EVALUATION RESULTS ===")
        print(f"Test Loss : {test_loss:.4f}")
        print(f"BLEU-1 score : {BLEU1:.4f}")
        print(f"BLEU-4 score : {BLEU4:.4f}")
    except Exception as e:
        print(f"Error evaluating captions: {e}")
        print(f"Predicted captions saved to: {pred_annotations_file}")

        
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', default='caption_model', type=str, required=True)
    parser.add_argument('--image_dir', type=str, default="ms_coco_caption/val2017", help='input image for generating caption')
    parser.add_argument('--caption_path', type=str, default="ms_coco_caption/annotations/captions_val2017.json", help='test captions for evaluation')
    parser.add_argument('--encoder_path', type=str, default='model/caption_model/encoder-best.ckpt', help='path for trained encoder')
    parser.add_argument('--decoder_path', type=str, default='model/caption_model/decoder-best.ckpt', help='path for trained decoder')
    parser.add_argument('--vocab_path', type=str, default='./vocab/merged_vocab3.pkl', help='path for vocabulary wrapper')
    
    # Model parameters (should be same as paramters in train.py)
    parser.add_argument('--embed_size', type=int, default=300, help='dimension of word embedding vectors')
    parser.add_argument('--hidden_size', type=int, default=512, help='dimension of lstm hidden states')
    parser.add_argument('--num_layers', type=int, default=1, help='number of layers in lstm')
    
    parser.add_argument('--stochastic', type=bool, default=False, help='stochastic or deterministic generator')
    parser.add_argument('--temperature', type=float, default=1, help='temperature')
    parser.add_argument('--pretrained', type=bool, default=False)
    args = parser.parse_args()
    main(args)