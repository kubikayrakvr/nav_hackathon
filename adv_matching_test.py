import pandas as pd
import numpy as np
import re
import gc
from tqdm import tqdm
import warnings
from collections import Counter, defaultdict
import time
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    classification_report
)

warnings.filterwarnings('ignore')

print("🧪 Address Matching System - Accuracy Testing (Using Your Exact System)")
print("=" * 80)

# Configuration for reasonable speed while maintaining accuracy
TEST_SIZE = 0.15  # 15% for testing
MAX_TRAIN_FOR_SPEED = 25000  # Reasonable limit for speed
MAX_TEST_SAMPLE = 3000   # Reasonable test size
RANDOM_STATE = 42

# Load normalized training data
print("📊 Loading normalized training data...")

try:
    train_data = pd.read_csv("train_normalized.csv")
    print(f"✓ Train data loaded: {len(train_data):,} records")
    
    # Verify required columns exist
    required_cols = ['normalized', 'label']
    missing_cols = [col for col in required_cols if col not in train_data.columns]
    if missing_cols:
        print(f"❌ Missing columns in train data: {missing_cols}")
        exit()
        
except FileNotFoundError:
    print("❌ train_normalized.csv not found! Run Part 1 first.")
    exit()
except Exception as e:
    print(f"❌ Error loading train data: {e}")
    exit()

# Data cleaning (same as your original)
print("🔍 Data quality control...")
initial_count = len(train_data)
train_data = train_data.dropna(subset=['normalized', 'label'])
train_data = train_data[train_data['normalized'].str.len() > 2]
train_data = train_data[train_data['normalized'] != '']
train_data.reset_index(drop=True, inplace=True)

print(f"✓ Data cleaned: {initial_count:,} -> {len(train_data):,} records")

# Smart sampling to keep reasonable speed while maintaining diversity
if len(train_data) > MAX_TRAIN_FOR_SPEED:
    print(f"🎯 Sampling for reasonable test speed...")
    
    # Stratified sampling to maintain label distribution
    label_counts = train_data['label'].value_counts()
    valid_labels = label_counts[label_counts >= 3].index
    
    train_filtered = train_data[train_data['label'].isin(valid_labels)]
    
    # Sample proportionally by label
    samples_per_label = max(3, MAX_TRAIN_FOR_SPEED // len(valid_labels))
    
    train_sample = train_filtered.groupby('label').apply(
        lambda x: x.sample(min(len(x), samples_per_label), random_state=RANDOM_STATE)
    ).reset_index(drop=True)
    
    train_data = train_sample.sample(
        n=min(MAX_TRAIN_FOR_SPEED, len(train_sample)), 
        random_state=RANDOM_STATE
    ).reset_index(drop=True)

print(f"✓ Final training data: {len(train_data):,} records")

# Split data for testing
print(f"🔄 Splitting data for testing...")

X = train_data['normalized'].values
y = train_data['label'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=TEST_SIZE, 
    random_state=RANDOM_STATE
)

# Limit test size for reasonable runtime
if len(X_test) > MAX_TEST_SAMPLE:
    print(f"🎯 Limiting test set to {MAX_TEST_SAMPLE:,} samples for speed...")
    indices = np.random.choice(len(X_test), MAX_TEST_SAMPLE, replace=False)
    X_test = X_test[indices]
    y_test = y_test[indices]

print(f"✓ Training set: {len(X_train):,} samples")
print(f"✓ Test set: {len(X_test):,} samples")

# Build address clustering from training data (EXACT same as your script)
print("📊 Building address clusters from training split...")
label_to_addresses = defaultdict(list)
address_to_label = {}

for addr, label in zip(X_train, y_train):
    normalized_addr = str(addr).strip()
    if normalized_addr and len(normalized_addr) > 2:
        label_to_addresses[label].append(normalized_addr)
        if normalized_addr not in address_to_label:
            address_to_label[normalized_addr] = label

# Remove duplicates from each label group (same as original)
for label in label_to_addresses:
    label_to_addresses[label] = list(set(label_to_addresses[label]))

train_addresses = list(address_to_label.keys())
fallback_label = Counter(y_train).most_common(1)[0][0] if len(y_train) > 0 else 0

print(f"✓ Unique training addresses: {len(train_addresses):,}")
print(f"✓ Unique training labels: {len(label_to_addresses):,}")
print(f"✓ Fallback label: {fallback_label}")

# Load YOUR EXACT matching libraries and setup
try:
    from sentence_transformers import SentenceTransformer, util
    import torch
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    from rapidfuzz import process, fuzz
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"⚡ Using device: {device}")
    
    print("🤖 Loading semantic model...")
    try:
        model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2', device=device)
        print("✓ Model successfully loaded")
    except Exception as e:
        print(f"⚠️ Model loading error, switching to CPU: {e}")
        device = 'cpu'
        model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2', device=device)
    
    # Smart sampling for large datasets (EXACT same logic as your script)
    if len(train_addresses) > 30000:
        print("🎯 Stratified sampling...")
        unique_labels = list(label_to_addresses.keys())
        max_samples_per_label = max(8, min(50, 30000 // len(unique_labels)))
        
        sampled_addresses = []
        for label in tqdm(unique_labels, desc="Stratified sampling"):
            addresses = label_to_addresses[label]
            if len(addresses) <= max_samples_per_label:
                sampled_addresses.extend(addresses)
            else:
                # Use better sampling strategy
                step = len(addresses) / max_samples_per_label
                indices = [int(i * step) for i in range(max_samples_per_label)]
                sampled_addresses.extend([addresses[i] for i in indices])
        
        train_addresses_sample = list(set(sampled_addresses))
        print(f"✓ Sample size: {len(train_addresses_sample):,}")
    else:
        train_addresses_sample = train_addresses
        print(f"✓ Using all addresses: {len(train_addresses_sample):,}")
    
    # Semantic encoding (EXACT same as your script)
    print("🧠 Creating semantic embeddings...")
    batch_size = min(128 if device == 'cuda' else 32, len(train_addresses_sample))
    
    try:
        embeddings = model.encode(
            train_addresses_sample, 
            convert_to_tensor=True, 
            device=device,
            batch_size=batch_size, 
            show_progress_bar=True,
            normalize_embeddings=True
        )
        print("✓ Semantic embeddings created")
    except Exception as e:
        print(f"⚠️ Embedding error: {e}")
        # Reduce batch size and retry
        batch_size = max(1, batch_size // 4)
        embeddings = model.encode(
            train_addresses_sample, 
            convert_to_tensor=True, 
            device=device,
            batch_size=batch_size, 
            show_progress_bar=True,
            normalize_embeddings=True
        )
    
    # TF-IDF setup (EXACT same as your script)
    print("📊 Creating TF-IDF vectors...")
    try:
        # Combined word and character-level TF-IDF
        tfidf_word = TfidfVectorizer(
            analyzer='word',
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.85,
            max_features=10000,
            sublinear_tf=True
        )
        
        tfidf_char = TfidfVectorizer(
            analyzer='char_wb',
            ngram_range=(3, 4),
            min_df=2,
            max_df=0.9,
            max_features=5000,
            sublinear_tf=True
        )
        
        tfidf_word_matrix = tfidf_word.fit_transform(train_addresses_sample)
        tfidf_char_matrix = tfidf_char.fit_transform(train_addresses_sample)
        
        print(f"✓ Word TF-IDF matrix: {tfidf_word_matrix.shape}")
        print(f"✓ Char TF-IDF matrix: {tfidf_char_matrix.shape}")
    except Exception as e:
        print(f"⚠️ TF-IDF error: {e}")
        # Fallback to simpler TF-IDF
        tfidf_word = TfidfVectorizer(
            analyzer='word',
            ngram_range=(1, 2),
            max_features=5000
        )
        tfidf_char = TfidfVectorizer(
            analyzer='char',
            ngram_range=(2, 3),
            max_features=3000
        )
        tfidf_word_matrix = tfidf_word.fit_transform(train_addresses_sample)
        tfidf_char_matrix = tfidf_char.fit_transform(train_addresses_sample)
    
    # YOUR EXACT balanced_ensemble_match function
    def balanced_ensemble_match(test_address):
        """EXACT COPY of your balanced matching function"""
        
        # Handle empty addresses
        if not test_address or len(str(test_address).strip()) <= 2:
            return fallback_label, 0.25, "empty_input"
        
        test_address = str(test_address).strip()
        
        # Direct exact match
        if test_address in address_to_label:
            return address_to_label[test_address], 0.95, "exact"
        
        # Pre-filtering with fuzzy matching
        try:
            quick_matches = process.extract(
                test_address, train_addresses_sample, 
                scorer=fuzz.ratio, 
                limit=min(25, len(train_addresses_sample)), 
                score_cutoff=60
            )
        except Exception as e:
            print(f"⚠️ Fuzzy matching error: {e}")
            return fallback_label, 0.3, "fuzzy_error"
        
        if not quick_matches:
            return fallback_label, 0.3, "no_matches"
        
        # Extract candidates
        candidates = [match[0] for match in quick_matches]
        try:
            candidate_indices = [train_addresses_sample.index(addr) for addr in candidates]
        except ValueError as e:
            # Handle case where address not in sample
            candidate_indices = []
            for addr in candidates:
                try:
                    candidate_indices.append(train_addresses_sample.index(addr))
                except ValueError:
                    continue
            
            if not candidate_indices:
                return fallback_label, 0.3, "index_error"
        
        # Semantic similarity computation
        try:
            query_embed = model.encode(test_address, convert_to_tensor=True, device=device, normalize_embeddings=True)
            candidate_embeds = embeddings[candidate_indices]
            semantic_scores = util.pytorch_cos_sim(query_embed, candidate_embeds)[0].cpu().numpy()
        except Exception as e:
            print(f"⚠️ Semantic scoring error: {e}")
            semantic_scores = np.array([0.5] * len(candidate_indices))
        
        # Word-level TF-IDF similarity
        try:
            test_word_tfidf = tfidf_word.transform([test_address])
            candidate_word_tfidf = tfidf_word_matrix[candidate_indices]
            word_tfidf_scores = cosine_similarity(test_word_tfidf, candidate_word_tfidf).flatten()
        except Exception as e:
            print(f"⚠️ Word TF-IDF scoring error: {e}")
            word_tfidf_scores = np.array([0.5] * len(candidate_indices))
        
        # Character-level TF-IDF similarity
        try:
            test_char_tfidf = tfidf_char.transform([test_address])
            candidate_char_tfidf = tfidf_char_matrix[candidate_indices]
            char_tfidf_scores = cosine_similarity(test_char_tfidf, candidate_char_tfidf).flatten()
        except Exception as e:
            print(f"⚠️ Char TF-IDF scoring error: {e}")
            char_tfidf_scores = np.array([0.5] * len(candidate_indices))
        
        # Enhanced fuzzy scoring with multiple metrics
        fuzzy_scores = []
        for i, candidate in enumerate(candidates[:len(candidate_indices)]):
            try:
                ratio_score = fuzz.ratio(test_address, candidate)
                token_sort_score = fuzz.token_sort_ratio(test_address, candidate)
                partial_score = fuzz.partial_ratio(test_address, candidate)
                token_set_score = fuzz.token_set_ratio(test_address, candidate)
            except Exception:
                ratio_score = token_sort_score = partial_score = token_set_score = 50
            
            # Balanced fuzzy scoring
            combined_fuzzy = (ratio_score * 0.3 + 
                            token_sort_score * 0.25 + 
                            partial_score * 0.25 + 
                            token_set_score * 0.2) / 100
            
            fuzzy_scores.append(combined_fuzzy)
        
        # Balanced ensemble scoring - equal weights approach
        candidate_scores = defaultdict(list)
        
        for i in range(min(len(candidates), len(candidate_indices))):
            candidate = candidates[i]
            label = address_to_label.get(candidate, fallback_label)
            
            # Get all similarity scores with bounds checking
            semantic_score = semantic_scores[i] if i < len(semantic_scores) else 0.5
            word_score = word_tfidf_scores[i] if i < len(word_tfidf_scores) else 0.5
            char_score = char_tfidf_scores[i] if i < len(char_tfidf_scores) else 0.5
            fuzzy_score = fuzzy_scores[i] if i < len(fuzzy_scores) else 0.5
            
            # Balanced ensemble with equal weighting
            combined_score = (semantic_score * 0.3 + 
                            word_score * 0.25 + 
                            char_score * 0.2 + 
                            fuzzy_score * 0.25)
            
            candidate_scores[label].append(combined_score)
        
        # Label selection with consensus weighting
        if candidate_scores:
            label_final_scores = {}
            for label, scores in candidate_scores.items():
                # Use max score with slight consensus bonus
                max_score = max(scores)
                avg_score = np.mean(scores)
                consensus_bonus = min(0.05, len(scores) * 0.01)  # Small bonus for multiple matches
                
                # Balanced final score
                label_final_scores[label] = (max_score * 0.8 + avg_score * 0.2) + consensus_bonus
            
            best_label = max(label_final_scores.items(), key=lambda x: x[1])[0]
            best_score = max(label_final_scores.values())
            
            # Confidence calibration
            confidence = min(0.92, max(0.15, best_score * 0.95))
            
            if confidence > 0.35:
                return best_label, confidence, "balanced_ensemble"
        
        # Fallback with weighted voting
        if candidate_scores:
            weighted_votes = []
            for label, scores in candidate_scores.items():
                weight = sum(s for s in scores if s > 0.4)
                weighted_votes.extend([label] * max(1, int(weight * 10)))
            
            if weighted_votes:
                most_common = Counter(weighted_votes).most_common(1)[0][0]
                return most_common, 0.35, "weighted_fallback"
        
        return fallback_label, 0.25, "final_fallback"
    
    ADVANCED_MATCHING_AVAILABLE = True
    print("✓ Your exact advanced matching system loaded successfully!")

except ImportError as e:
    print(f"❌ Required libraries missing: {e}")
    print("💡 Install: pip install sentence-transformers scikit-learn rapidfuzz torch")
    
    ADVANCED_MATCHING_AVAILABLE = False
    
    # Fallback function (same as your original)
    def simple_fuzzy_match(test_address, train_addresses, address_to_label):
        """Simple fuzzy matching fallback (from your original script)"""
        if not test_address or len(str(test_address).strip()) <= 2:
            return fallback_label, 0.25, "empty_simple"
        
        test_address = str(test_address).strip()
        
        if test_address in address_to_label:
            return address_to_label[test_address], 0.95, "exact_simple"
        
        # Simple token-based similarity with partial matching
        test_tokens = set(test_address.split())
        best_match = None
        best_score = 0
        
        # Limit search for performance
        search_addresses = train_addresses[:min(10000, len(train_addresses))]
        
        for train_addr in search_addresses:
            train_tokens = set(train_addr.split())
            if test_tokens and train_tokens:
                # Jaccard similarity
                overlap = len(test_tokens.intersection(train_tokens))
                union = len(test_tokens.union(train_tokens))
                jaccard_score = overlap / union if union > 0 else 0
                
                # String similarity
                string_sim = fuzz.ratio(test_address, train_addr) / 100 if 'fuzz' in globals() else 0.5
                
                # Combined score
                combined_score = (jaccard_score * 0.6 + string_sim * 0.4)
                
                if combined_score > best_score:
                    best_score = combined_score
                    best_match = train_addr
        
        if best_match and best_score > 0.4:
            return address_to_label[best_match], best_score * 0.8, "simple_match"
        
        return fallback_label, 0.25, "simple_fallback"

# Test YOUR EXACT matching system
print("\n🚀 Testing your EXACT matching system...")

predicted_labels = []
confidence_scores = []
match_types = []

start_time = time.time()

if ADVANCED_MATCHING_AVAILABLE:
    print("Using your advanced balanced ensemble matching...")
    for addr in tqdm(X_test, desc="🔍 Advanced matching"):
        try:
            label, confidence, match_type = balanced_ensemble_match(addr)
            predicted_labels.append(label)
            confidence_scores.append(confidence)
            match_types.append(match_type)
        except Exception as e:
            print(f"⚠️ Matching error for '{addr[:50]}...': {e}")
            predicted_labels.append(fallback_label)
            confidence_scores.append(0.25)
            match_types.append("error_fallback")
else:
    print("Using your simple fallback matching...")
    for addr in tqdm(X_test, desc="🔍 Simple matching"):
        try:
            label, confidence, match_type = simple_fuzzy_match(addr, train_addresses, address_to_label)
            predicted_labels.append(label)
            confidence_scores.append(confidence)
            match_types.append(match_type)
        except Exception as e:
            print(f"⚠️ Simple matching error: {e}")
            predicted_labels.append(fallback_label)
            confidence_scores.append(0.25)
            match_types.append("error_simple")

end_time = time.time()
processing_time = end_time - start_time

# Calculate metrics
print("\n📊 ACCURACY ANALYSIS OF YOUR EXACT SYSTEM")
print("=" * 60)

# Basic metrics
accuracy = accuracy_score(y_test, predicted_labels)
f1_macro = f1_score(y_test, predicted_labels, average='macro', zero_division=0)
f1_micro = f1_score(y_test, predicted_labels, average='micro', zero_division=0)
f1_weighted = f1_score(y_test, predicted_labels, average='weighted', zero_division=0)
precision_macro = precision_score(y_test, predicted_labels, average='macro', zero_division=0)
recall_macro = recall_score(y_test, predicted_labels, average='macro', zero_division=0)

print(f"🎯 Overall Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"📈 F1 Score (Macro): {f1_macro:.4f}")
print(f"📈 F1 Score (Micro): {f1_micro:.4f}")
print(f"📈 F1 Score (Weighted): {f1_weighted:.4f}")
print(f"🔍 Precision (Macro): {precision_macro:.4f}")
print(f"🔍 Recall (Macro): {recall_macro:.4f}")

print(f"\n⚡ Processing Time: {processing_time:.2f} seconds")
print(f"🏃‍♂️ Processing Speed: {len(X_test)/max(processing_time, 0.001):.2f} addresses/second")
print(f"📊 Average Confidence: {np.mean(confidence_scores):.3f}")

# Match type performance analysis (same as your original)
print(f"\n📈 MATCH TYPE PERFORMANCE:")
match_type_counts = Counter(match_types)
for match_type, count in match_type_counts.most_common():
    mask = np.array(match_types) == match_type
    type_accuracy = accuracy_score(np.array(y_test)[mask], np.array(predicted_labels)[mask])
    percentage = (count / len(match_types)) * 100
    print(f"  {match_type}: {count:,} ({percentage:.1f}%) - Accuracy: {type_accuracy:.4f}")

# Confidence vs Accuracy analysis (same as your original)
print(f"\n📊 CONFIDENCE VS ACCURACY ANALYSIS:")
confidence_bins = [(0.0, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0)]

for low, high in confidence_bins:
    mask = (np.array(confidence_scores) >= low) & (np.array(confidence_scores) < high)
    if np.any(mask):
        bin_accuracy = accuracy_score(np.array(y_test)[mask], np.array(predicted_labels)[mask])
        bin_count = np.sum(mask)
        print(f"  Confidence {low:.1f}-{high:.1f}: {bin_count:,} samples, Accuracy: {bin_accuracy:.4f}")

# Error analysis
print(f"\n🔍 ERROR ANALYSIS:")
errors_mask = np.array(y_test) != np.array(predicted_labels)
if np.any(errors_mask):
    error_indices = np.where(errors_mask)[0]
    n_errors = min(10, len(error_indices))
    
    print(f"Showing {n_errors} example errors:")
    print(f"{'Address':<50} {'True':<8} {'Pred':<8} {'Conf':<6} {'Type':<15}")
    print("=" * 90)
    
    for i in range(n_errors):
        idx = error_indices[i]
        addr = str(X_test[idx])[:47] + "..." if len(str(X_test[idx])) > 50 else str(X_test[idx])
        true_label = y_test[idx]
        pred_label = predicted_labels[idx]
        conf = confidence_scores[idx]
        match_type = match_types[idx]
        
        print(f"{addr:<50} {true_label:<8} {pred_label:<8} {conf:<6.3f} {match_type:<15}")

# Save comprehensive results
print(f"\n💾 Saving test results...")

test_results = pd.DataFrame({
    'test_address': X_test,
    'true_label': y_test,
    'predicted_label': predicted_labels,
    'confidence': confidence_scores,
    'match_type': match_types,
    'correct': (np.array(y_test) == np.array(predicted_labels))
})

test_results.to_csv('your_system_test_results.csv', index=False)
print("✓ Test results saved: your_system_test_results.csv")

# Save metrics summary
metrics_summary = {
    'test_size': len(X_test),
    'train_size': len(X_train),
    'accuracy': accuracy,
    'f1_macro': f1_macro,
    'f1_micro': f1_micro,
    'f1_weighted': f1_weighted,
    'precision_macro': precision_macro,
    'recall_macro': recall_macro,
    'processing_time': processing_time,
    'avg_confidence': np.mean(confidence_scores),
    'matching_system': 'advanced' if ADVANCED_MATCHING_AVAILABLE else 'simple',
    'device_used': device if ADVANCED_MATCHING_AVAILABLE else 'N/A'
}

metrics_df = pd.DataFrame([metrics_summary])
metrics_df.to_csv('your_system_metrics.csv', index=False)
print("✓ Metrics summary saved: your_system_metrics.csv")

print(f"\n🎉 TESTING YOUR EXACT SYSTEM COMPLETE!")
print("=" * 80)
print(f"🎯 Final F1 Score (Weighted): {f1_weighted:.4f}")
print(f"🎯 Final Accuracy: {accuracy:.4f}")
print(f"⚡ Total Runtime: {processing_time:.1f} seconds")
print(f"🔬 System Tested: {'Your Advanced Ensemble' if ADVANCED_MATCHING_AVAILABLE else 'Your Simple Fallback'}")
print("=" * 80)

# Cleanup
gc.collect()
print("🧹 Memory cleanup completed!")