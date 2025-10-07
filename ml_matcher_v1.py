import pandas as pd
import numpy as np
import re
import torch
from transformers import AutoTokenizer, AutoModel
import faiss
from sklearn.model_selection import train_test_split
from collections import Counter
import time
import json

class TurkishAddressMatcher:
    def __init__(self, model_name="dbmdz/bert-base-turkish-128k-cased"):
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        self.index = None
        self.train_embeddings = None
        self.train_labels = None
        self.label_map = {}  # Map from label to actual address for reference
        
    def clean_address(self, text):
        """Clean and standardize address text"""
        if not isinstance(text, str):
            return ""
            
        text = text.strip()
        text = re.sub(r'\s+', ' ', text)  # Ensure single spaces
        
        # Handle common Turkish address abbreviations
        replacements = {
            ' sk ': ' sokak ',
            ' cd ': ' cadde ',
            ' mh ': ' mahalle ',
            ' no ': ' numara ',
            ' apt ': ' apartmanı ',
            ' blv ': ' bulvarı ',
            ' bl ': ' bulvarı ',
            ' mah ': ' mahalle ',
            ' cad ': ' cadde ',
            ' sok ': ' sokak ',
            ' bul ': ' bulvarı ',
        }
        
        for abbr, full in replacements.items():
            text = text.replace(abbr, full)
            
        return text
    
    def load_data(self, train_path, test_path):
        """Load and preprocess the training and test data"""
        print("Loading training data...")
        train_df = pd.read_csv(train_path)
        print(f"Training data shape: {train_df.shape}")
        
        print("Loading test data...")
        test_df = pd.read_csv(test_path)
        print(f"Test data shape: {test_df.shape}")
        
        # Clean addresses
        print("Cleaning addresses...")
        train_df['cleaned_address'] = train_df['normalized_address'].apply(self.clean_address)
        test_df['cleaned_address'] = test_df['normalized_address'].apply(self.clean_address)
        
        # Create label mapping for reference
        for label in train_df['label'].unique():
            example_address = train_df[train_df['label'] == label].iloc[0]['cleaned_address']
            self.label_map[label] = example_address
            
        return train_df, test_df
    
    def initialize_model(self):
        """Initialize the Turkish BERT model and tokenizer"""
        print("Initializing Turkish BERT model...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModel.from_pretrained(self.model_name)
        
        # Use GPU if available
        if torch.cuda.is_available():
            self.model = self.model.cuda()
            print("Using GPU for model inference")
        else:
            print("Using CPU for model inference")
    
    def generate_embeddings(self, texts, batch_size=256):
        """Generate embeddings for a list of texts"""
        if self.model is None:
            self.initialize_model()
            
        all_embeddings = []
        
        self.model.eval()  # Set model to evaluation mode
        
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i:i+batch_size]
                
                # Tokenize batch
                inputs = self.tokenizer(
                    batch_texts, 
                    padding=True, 
                    truncation=True, 
                    max_length=128, 
                    return_tensors="pt"
                )
                
                # Move to GPU if available
                if torch.cuda.is_available():
                    inputs = {k: v.cuda() for k, v in inputs.items()}
                
                # Generate embeddings
                outputs = self.model(**inputs)
                
                # Use mean pooling of all token embeddings
                embeddings = outputs.last_hidden_state.mean(dim=1)
                
                # Move to CPU and convert to numpy
                if torch.cuda.is_available():
                    embeddings = embeddings.cpu()
                
                all_embeddings.append(embeddings.numpy())
                
        return np.vstack(all_embeddings)
    
    def build_index(self, embeddings):
        """Build FAISS index for efficient similarity search"""
        dimension = embeddings.shape[1]
        
        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(embeddings)
        
        # Create index
        quantizer = faiss.IndexFlatIP(dimension)  # Inner product for cosine similarity
        index = faiss.IndexIVFFlat(quantizer, dimension, 1000, faiss.METRIC_INNER_PRODUCT)
        
        # Train index
        index.train(embeddings)
        
        # Add embeddings to index
        index.add(embeddings)
        
        return index
    
    def train(self, train_df):
        """Train the matcher by generating embeddings and building index"""
        print("Generating embeddings for training addresses...")
        start_time = time.time()
        
        # Generate embeddings
        self.train_embeddings = self.generate_embeddings(train_df['cleaned_address'].tolist())
        self.train_labels = train_df['label'].values
        
        print(f"Generated {self.train_embeddings.shape[0]} embeddings in {time.time() - start_time:.2f} seconds")
        
        print("Building FAISS index...")
        start_time = time.time()
        
        # Build index
        self.index = self.build_index(self.train_embeddings)
        
        print(f"Built index in {time.time() - start_time:.2f} seconds")
    
    def predict(self, test_df, k=5, threshold=0.7):
        """Predict labels for test addresses"""
        if self.index is None:
            raise ValueError("Model must be trained before prediction")
        
        print("Generating embeddings for test addresses...")
        start_time = time.time()
        
        # Generate embeddings for test addresses
        test_embeddings = self.generate_embeddings(test_df['cleaned_address'].tolist())
        
        print(f"Generated {test_embeddings.shape[0]} test embeddings in {time.time() - start_time:.2f} seconds")
        
        # Normalize for cosine similarity
        faiss.normalize_L2(test_embeddings)
        
        print("Searching for nearest neighbors...")
        start_time = time.time()
        
        # Search for k nearest neighbors
        D, I = self.index.search(test_embeddings, k)
        
        print(f"Search completed in {time.time() - start_time:.2f} seconds")
        
        # Assign labels based on nearest neighbors
        predictions = []
        confidence_scores = []
        
        for i in range(len(test_embeddings)):
            # Get indices and distances of nearest neighbors
            neighbor_indices = I[i]
            distances = D[i]
            
            # Get labels of nearest neighbors
            neighbor_labels = [self.train_labels[idx] for idx in neighbor_indices if idx != -1]
            
            if not neighbor_labels:
                predictions.append(None)
                confidence_scores.append(0.0)
                continue
            
            # Count occurrences of each label
            label_counts = Counter(neighbor_labels)
            
            # Get the most common label
            most_common_label, count = label_counts.most_common(1)[0]
            
            # Calculate confidence based on proportion and average distance
            proportion = count / len(neighbor_labels)
            avg_distance = np.mean([d for d, idx in zip(distances, neighbor_indices) 
                                  if idx != -1 and self.train_labels[idx] == most_common_label])
            
            confidence = proportion * avg_distance
            
            if confidence >= threshold:
                predictions.append(most_common_label)
                confidence_scores.append(confidence)
            else:
                predictions.append(None)
                confidence_scores.append(confidence)
        
        return predictions, confidence_scores
    
    def save_model(self, path):
        """Save the model components"""
        import os
        
        # Create directory if it doesn't exist
        os.makedirs(path, exist_ok=True)
        
        # Save FAISS index
        faiss.write_index(self.index, f"{path}/index.faiss")
        
        # Save embeddings and labels
        np.save(f"{path}/train_embeddings.npy", self.train_embeddings)
        np.save(f"{path}/train_labels.npy", self.train_labels)
        
        # Save label map
        with open(f"{path}/label_map.json", "w", encoding="utf-8") as f:
            json.dump(self.label_map, f, ensure_ascii=False, indent=2)
        
        # Save model and tokenizer
        self.model.save_pretrained(f"{path}/model")
        self.tokenizer.save_pretrained(f"{path}/tokenizer")
        
        print(f"Model saved to {path}")
    
    def load_model(self, path):
        """Load a previously saved model"""
        import os
        
        # Load FAISS index
        self.index = faiss.read_index(f"{path}/index.faiss")
        
        # Load embeddings and labels
        self.train_embeddings = np.load(f"{path}/train_embeddings.npy")
        self.train_labels = np.load(f"{path}/train_labels.npy")
        
        # Load label map
        with open(f"{path}/label_map.json", "r", encoding="utf-8") as f:
            self.label_map = json.load(f)
        
        # Load model and tokenizer
        self.model = AutoModel.from_pretrained(f"{path}/model")
        self.tokenizer = AutoTokenizer.from_pretrained(f"{path}/tokenizer")
        
        # Move to GPU if available
        if torch.cuda.is_available():
            self.model = self.model.cuda()
        
        print(f"Model loaded from {path}")

def main():
    """Main function to run the address matching pipeline"""
    # Initialize the matcher
    matcher = TurkishAddressMatcher()
    
    # Load data
    train_df, test_df = matcher.load_data(
        "train_normalized_addresses.csv", 
        "test_normalized_addresses.csv"
    )
    
    # Initialize model
    matcher.initialize_model()
    
    # Train (generate embeddings and build index)
    matcher.train(train_df)
    
    # Make predictions
    predictions, confidence_scores = matcher.predict(test_df, k=5, threshold=0.7)
    
    # Add predictions to test dataframe
    test_df['predicted_label'] = predictions
    test_df['confidence'] = confidence_scores
    
    # Save results
    test_df.to_csv("test_address_predictions.csv", index=False)
    print("Predictions saved to test_address_predictions.csv")
    
    # Save model for future use
    matcher.save_model("turkish_address_matcher_model")
    
    # Print some statistics
    matched_count = sum(1 for p in predictions if p is not None)
    print(f"Matched {matched_count} out of {len(predictions)} addresses ({matched_count/len(predictions)*100:.2f}%)")
    
    # Show some examples
    print("\nExample predictions:")
    for i in range(min(5, len(test_df))):
        address = test_df.iloc[i]['cleaned_address']
        pred_label = test_df.iloc[i]['predicted_label']
        confidence = test_df.iloc[i]['confidence']
        
        if pred_label:
            example_address = matcher.label_map.get(pred_label, "Unknown")
            print(f"Test: {address}")
            print(f"Predicted: {pred_label} (confidence: {confidence:.3f})")
            print(f"Example match: {example_address}")
        else:
            print(f"Test: {address}")
            print(f"Predicted: No match found (confidence: {confidence:.3f})")
        print()

if __name__ == "__main__":
    main()