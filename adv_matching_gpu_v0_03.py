import pandas as pd
import numpy as np
import re
import gc
from tqdm import tqdm
import warnings
from collections import Counter, defaultdict
import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
import time
import os
from sklearn.model_selection import train_test_split
import threading
from functools import partial
import psutil
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel, BertModel, BertTokenizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
import Levenshtein
from rapidfuzz import fuzz, process
import jellyfish
import faiss
from sentence_transformers import SentenceTransformer

warnings.filterwarnings('ignore')

# GPU optimization
torch.set_grad_enabled(False)
torch.backends.cudnn.benchmark = True

# Use all available GPU memory
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# MAX PERFORMANCE: Use all available resources
N_CORES = mp.cpu_count()
N_THREADS = min(32, N_CORES * 4)  # More threads for GPU utilization
print(f"Turkish Address Matching System - Transformer GPU Version")
print(f"CPU Cores: {N_CORES}, Using {N_THREADS} threads")
print(f"GPU: {torch.cuda.get_device_name() if torch.cuda.is_available() else 'None'}")

# Load improved normalized data
print("\nLoading improved normalized data...")

try:
    train_data = pd.read_csv("train_normalized_improved.csv")
    print(f"Train data loaded: {len(train_data):,} records")
    
    required_train_cols = ['normalized', 'label']
    missing_cols = [col for col in required_train_cols if col not in train_data.columns]
    if missing_cols:
        print(f"Missing columns in train data: {missing_cols}")
        exit()
        
except FileNotFoundError:
    print("train_normalized_improved.csv not found!")
    exit()
except Exception as e:
    print(f"Train data loading error: {e}")
    exit()

try:
    test_data = pd.read_csv("test_normalized_improved.csv")
    print(f"Test data loaded: {len(test_data):,} records")
    
    required_test_cols = ['id', 'address', 'normalized']
    missing_cols = [col for col in required_test_cols if col not in test_data.columns]
    if missing_cols:
        print(f"Missing columns in test data: {missing_cols}")
        exit()
    
    original_test_ids = test_data['id'].copy()
    print("Test IDs preserved")
    
except FileNotFoundError:
    print("test_normalized_improved.csv not found!")
    exit()
except Exception as e:
    print(f"Test data loading error: {e}")
    exit()

# Load Turkish geographic data
try:
    cities_data = pd.read_csv("address_dataset/iller.csv")
    districts_data = pd.read_csv("address_dataset/ilceler.csv")
    
    print(f"Loaded {len(cities_data)} Turkish cities")
    print(f"Loaded {len(districts_data)} Turkish districts")
    
    turkish_cities = cities_data['ilAdi'].str.lower().tolist()
    turkish_districts = districts_data['ilceAdi'].str.lower().tolist()
    
except FileNotFoundError:
    print("Turkish geographic data files not found. Using built-in fallback list.")
    turkish_cities = [
        'adana', 'adiyaman', 'afyon', 'ağrı', 'amasya', 'ankara', 'antalya', 'artvin',
        'aydın', 'balıkesir', 'bilecik', 'bingöl', 'bitlis', 'bolu', 'burdur', 'bursa',
        'çanakkale', 'çankırı', 'çorum', 'denizli', 'diyarbakır', 'edirne', 'elazığ',
        'erzincan', 'erzurum', 'eskişehir', 'gaziantep', 'giresun', 'gümüşhane', 'hakkari',
        'hatay', 'ısparta', 'mersin', 'istanbul', 'izmir', 'kars', 'kastamonu', 'kayseri',
        'kırklareli', 'kırşehir', 'kocaeli', 'konya', 'kütahya', 'malatya', 'manisa',
        'kahramanmaraş', 'mardin', 'muğla', 'muş', 'nevşehir', 'niğde', 'ordu', 'rize',
        'sakarya', 'samsun', 'siirt', 'sinop', 'sivas', 'tekirdağ', 'tokat', 'trabzon',
        'tunceli', 'şanlıurfa', 'uşak', 'van', 'yozgat', 'zonguldak', 'aksaray', 'bayburt',
        'karaman', 'kırıkkale', 'batman', 'şırnak', 'bartın', 'ardahan', 'ığdır', 'yalova',
        'karabük', 'kilis', 'osmaniye', 'düzce'
    ]
    
    turkish_districts = [
        'bornova', 'karşıyaka', 'konak', 'bayraklı', 'çiğli', 'buca', 'balçova', 'narlıdere',
        'güzelbahçe', 'urla', 'seferihisar', 'menderes', 'gaziemir', 'torbalı', 'kemalpaşa',
        'bergama', 'aliağa', 'menemen', 'foça', 'dikili', 'kınık', 'kiraz', 'ödemiş', 'beydağ',
        'tire', 'bayındır', 'selçuk', 'torbalı', 'çeşme', 'karaburun'
    ]

# Create validation set
print("\nCreating validation set...")
train_addr, val_addr, train_labels, val_labels = train_test_split(
    train_data['normalized'], train_data['label'], 
    test_size=0.15, random_state=42, stratify=train_data['label']
)

print(f"Train set: {len(train_addr):,} samples")
print(f"Validation set: {len(val_addr):,} samples")

# Data cleaning
print("\nEnhanced data quality control...")

initial_train_count = len(train_addr)
train_mask = (
    train_addr.notna() & 
    (train_addr.str.len() > 3) & 
    (train_addr != '') &
    train_labels.notna()
)
train_addr = train_addr[train_mask]
train_labels = train_labels[train_mask]

print(f"Train data cleaned: {initial_train_count:,} -> {len(train_addr):,} records")

val_mask = (
    val_addr.notna() & 
    (val_addr.str.len() > 3) & 
    (val_addr != '') &
    val_labels.notna()
)
val_addr = val_addr[val_mask]
val_labels = val_labels[val_mask]

print(f"Validation data cleaned: {len(val_addr):,} records")

initial_test_count = len(test_data)
test_data['normalized'] = test_data['normalized'].fillna('')
test_data.loc[test_data['normalized'].str.len() <= 3, 'normalized'] = ''
print(f"Test data processed: {initial_test_count:,} records maintained")

# Enhanced Turkish Address Component Extraction with GPU support
class TurkishAddressExtractor:
    """Advanced Turkish address component extractor with GPU acceleration"""
    
    def __init__(self, cities, districts):
        self.cities = set(cities)
        self.districts = set(districts)
        
        # Extended Turkish address patterns
        self.component_patterns = {
            'mahalle': ['mahalle', 'mah'],
            'sokak': ['sokak', 'sok'],
            'cadde': ['cadde', 'cad'],
            'bulvar': ['bulvar', 'blv'],
            'apartman': ['apartman', 'apt'],
            'sitesi': ['sitesi', 'site'],
            'blok': ['blok'],
            'kat': ['kat'],
            'daire': ['daire', 'dair']
        }
        
        # Precompile patterns for performance
        self.postal_code_pattern = re.compile(r'\b\d{5}\b')
        self.number_pattern = re.compile(r'\b\d+(?:/\d+)?\b')
        
    def extract_components(self, address):
        """Extract comprehensive address components with GPU-optimized processing"""
        if not address or not isinstance(address, str):
            return self._empty_components()
            
        address = address.lower().strip()
        
        components = {
            'mahalle': None,
            'sokak': None,
            'cadde': None,
            'bulvar': None,
            'apartman': None,
            'sitesi': None,
            'blok': None,
            'numbers': [],
            'district': None,
            'city': None,
            'postal_code': None,
            'tokens': address.split(),
            'length': len(address)
        }
        
        # Extract postal codes
        postal_match = self.postal_code_pattern.search(address)
        if postal_match:
            components['postal_code'] = postal_match.group()
        
        # Extract numbers
        number_matches = self.number_pattern.findall(address)
        for num_str in number_matches:
            if '/' in num_str:
                parts = num_str.split('/')
                for part in parts:
                    if part.isdigit():
                        components['numbers'].append(int(part))
            elif num_str.isdigit():
                components['numbers'].append(int(num_str))
        
        # Extract components using keyword matching
        words = address.split()
        for i, word in enumerate(words):
            word_clean = re.sub(r'[^\w]', '', word)
            
            # Component matching
            if any(pattern in word for pattern in self.component_patterns['mahalle']):
                if i > 0:
                    components['mahalle'] = words[i-1]
            
            elif any(pattern in word for pattern in self.component_patterns['sokak']):
                if i > 0:
                    components['sokak'] = words[i-1]
            
            elif any(pattern in word for pattern in self.component_patterns['cadde']):
                if i > 0:
                    components['cadde'] = words[i-1]
            
            elif any(pattern in word for pattern in self.component_patterns['bulvar']):
                if i > 0:
                    components['bulvar'] = words[i-1]
            
            # Geographic components
            if word_clean in self.cities:
                components['city'] = word_clean
            elif word_clean in self.districts:
                components['district'] = word_clean
        
        return components
    
    def _empty_components(self):
        return {
            'mahalle': None, 'sokak': None, 'cadde': None, 'bulvar': None,
            'apartman': None, 'sitesi': None, 'blok': None, 'numbers': [],
            'district': None, 'city': None, 'postal_code': None,
            'tokens': [], 'length': 0
        }

# Transformer-based Turkish Address Matcher
class TransformerTurkishMatcher:
    """Transformer-based Turkish address matcher with GPU acceleration"""
    
    def __init__(self, train_addresses, address_to_label, extractor, fallback_label):
        self.train_addresses = train_addresses
        self.address_to_label = address_to_label
        self.extractor = extractor
        self.fallback_label = fallback_label
        
        # Load Turkish BERT model
        print("Loading Turkish BERT model...")
        self.model_name = "dbmdz/bert-base-turkish-cased"
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModel.from_pretrained(self.model_name).to(device)
        self.model.eval()
        
        # Build FAISS index for similarity search
        print("Building FAISS index with GPU acceleration...")
        self._build_faiss_index()
        
        # Build component indices
        print("Building component indices...")
        self._build_component_indices()
        
        print(f"Transformer matcher initialized with {len(train_addresses):,} addresses")
    
    def _build_faiss_index(self):
        """Build FAISS index for fast similarity search"""
        # Use a subset for memory efficiency
        sample_size = min(30000, len(self.train_addresses))
        self.index_addresses = self.train_addresses[:sample_size]
        
        # Generate embeddings
        print("Generating embeddings...")
        embeddings = []
        batch_size = 256
        
        for i in tqdm(range(0, len(self.index_addresses), batch_size), desc="Generating embeddings"):
            batch_texts = self.index_addresses[i:i+batch_size]
            inputs = self.tokenizer(
                batch_texts, 
                padding=True, 
                truncation=True, 
                max_length=128, 
                return_tensors="pt"
            ).to(device)
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                batch_embeddings = outputs.last_hidden_state.mean(dim=1).cpu().numpy()
                embeddings.append(batch_embeddings)
        
        embeddings = np.vstack(embeddings)
        
        # Build FAISS index
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        
        if faiss.get_num_gpus() > 0:
            # Use GPU if available
            res = faiss.StandardGpuResources()
            self.index = faiss.index_cpu_to_gpu(res, 0, self.index)
        
        self.index.add(embeddings.astype('float32'))
        self.addr_to_idx = {addr: i for i, addr in enumerate(self.index_addresses)}
        
        print(f"FAISS index built with {len(self.index_addresses):,} embeddings")
    
    def _build_component_indices(self):
        """Build component-based indices"""
        self.component_indices = {
            'mahalle': defaultdict(list),
            'sokak': defaultdict(list),
            'cadde': defaultdict(list),
            'bulvar': defaultdict(list),
            'number': defaultdict(list),
            'city': defaultdict(list),
            'district': defaultdict(list),
            'postal_code': defaultdict(list)
        }
        
        for addr in tqdm(self.train_addresses, desc="Building component indices"):
            components = self.extractor.extract_components(addr)
            label = self.address_to_label[addr]
            
            # Index components
            if components['mahalle']:
                self.component_indices['mahalle'][components['mahalle']].append((addr, label))
            if components['sokak']:
                self.component_indices['sokak'][components['sokak']].append((addr, label))
            if components['cadde']:
                self.component_indices['cadde'][components['cadde']].append((addr, label))
            if components['bulvar']:
                self.component_indices['bulvar'][components['bulvar']].append((addr, label))
            for num in components['numbers'][:3]:
                self.component_indices['number'][str(num)].append((addr, label))
            if components['city']:
                self.component_indices['city'][components['city']].append((addr, label))
            if components['district']:
                self.component_indices['district'][components['district']].append((addr, label))
            if components['postal_code']:
                self.component_indices['postal_code'][components['postal_code']].append((addr, label))
    
    def _get_embedding(self, text):
        """Get embedding for a single text"""
        inputs = self.tokenizer(
            text, 
            padding=True, 
            truncation=True, 
            max_length=128, 
            return_tensors="pt"
        ).to(device)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            embedding = outputs.last_hidden_state.mean(dim=1).cpu().numpy()
        
        return embedding.astype('float32')
    
    def _semantic_search(self, query, k=50):
        """Perform semantic search using FAISS"""
        query_embedding = self._get_embedding(query)
        
        # Search in FAISS index
        distances, indices = self.index.search(query_embedding, k)
        
        results = []
        for i, idx in enumerate(indices[0]):
            if idx < len(self.index_addresses):
                addr = self.index_addresses[idx]
                if addr in self.address_to_label:
                    similarity = 1.0 / (1.0 + distances[0][i])  # Convert distance to similarity
                    results.append((addr, self.address_to_label[addr], similarity))
        
        return results
    
    def _get_component_candidates(self, test_components):
        """Get candidates based on component matching"""
        candidate_scores = defaultdict(float)
        
        component_weights = {
            'postal_code': 1.0,
            'mahalle': 0.9,
            'sokak': 0.85,
            'cadde': 0.8,
            'bulvar': 0.75,
            'city': 0.7,
            'district': 0.65,
            'number': 0.5
        }
        
        for comp_type, weight in component_weights.items():
            comp_value = None
            
            if comp_type == 'number':
                for num in test_components['numbers'][:2]:
                    candidates = self.component_indices['number'].get(str(num), [])
                    for addr, label in candidates[:10]:
                        candidate_scores[(addr, label)] += weight
            else:
                comp_value = test_components.get(comp_type)
                if comp_value:
                    candidates = self.component_indices[comp_type].get(comp_value, [])
                    for addr, label in candidates[:15]:
                        candidate_scores[(addr, label)] += weight
        
        return candidate_scores
    
    def match(self, test_address):
        """Enhanced matching with transformer semantics"""
        if not test_address or len(str(test_address).strip()) <= 3:
            return self.fallback_label, 0.1, "empty"
        
        test_address = str(test_address).strip()
        
        # 1. Exact match
        if test_address in self.address_to_label:
            return self.address_to_label[test_address], 0.99, "exact"
        
        # 2. Extract components
        test_components = self.extractor.extract_components(test_address)
        
        # 3. Semantic search with transformer
        semantic_results = self._semantic_search(test_address, k=30)
        
        # 4. Component-based candidates
        component_candidates = self._get_component_candidates(test_components)
        
        # 5. Combine results
        all_candidates = {}
        
        # Add semantic results
        for addr, label, similarity in semantic_results:
            all_candidates[(addr, label)] = similarity
        
        # Add component results
        for (addr, label), score in component_candidates.items():
            current_score = all_candidates.get((addr, label), 0)
            all_candidates[(addr, label)] = max(current_score, score * 0.8)
        
        if not all_candidates:
            # Fallback fuzzy search
            try:
                fuzzy_candidates = process.extract(
                    test_address,
                    self.train_addresses[:2000],
                    scorer=fuzz.token_set_ratio,
                    limit=20,
                    score_cutoff=40
                )
                for candidate, score, _ in fuzzy_candidates:
                    if candidate in self.address_to_label:
                        label = self.address_to_label[candidate]
                        all_candidates[(candidate, label)] = score / 100
            except:
                pass
        
        if not all_candidates:
            return self.fallback_label, 0.15, "no_candidates"
        
        # 6. Select best candidate
        best_candidate = max(all_candidates.items(), key=lambda x: x[1])
        best_addr, best_label = best_candidate[0]
        best_score = best_candidate[1]
        
        # Calculate additional similarity metrics for confidence
        candidate_components = self.extractor.extract_components(best_addr)
        
        # Component overlap score
        component_overlap = 0
        key_components = ['mahalle', 'sokak', 'cadde', 'bulvar', 'city', 'district']
        for comp in key_components:
            test_val = test_components.get(comp)
            cand_val = candidate_components.get(comp)
            if test_val and cand_val and test_val == cand_val:
                component_overlap += 0.1
        
        # Number overlap
        test_nums = set(str(x) for x in test_components['numbers'][:3])
        cand_nums = set(str(x) for x in candidate_components['numbers'][:3])
        number_overlap = len(test_nums & cand_nums) * 0.05
        
        # Final confidence calculation
        final_confidence = min(0.95, best_score + component_overlap + number_overlap)
        
        if final_confidence > 0.6:
            match_type = "transformer_semantic"
        else:
            match_type = "low_confidence"
        
        return best_label, final_confidence, match_type

# Build address clusters
print("\nBuilding address clusters with parallel processing...")
label_to_addresses = defaultdict(set)
address_to_label = {}

def process_address_batch(batch_data):
    local_label_to_addresses = defaultdict(set)
    local_address_to_label = {}
    
    for addr, label in batch_data:
        normalized_addr = str(addr).strip()
        if normalized_addr and len(normalized_addr) > 3:
            local_label_to_addresses[label].add(normalized_addr)
            local_address_to_label[normalized_addr] = label
    
    return local_label_to_addresses, local_address_to_label

batch_size = max(1000, len(train_addr) // N_THREADS)
address_batches = []
for i in range(0, len(train_addr), batch_size):
    batch = list(zip(train_addr.iloc[i:i+batch_size], train_labels.iloc[i:i+batch_size]))
    address_batches.append(batch)

with ThreadPoolExecutor(max_workers=N_THREADS) as executor:
    futures = [executor.submit(process_address_batch, batch) for batch in address_batches]
    
    for future in tqdm(as_completed(futures), desc="Parallel address processing", total=len(futures)):
        local_label_to_addresses, local_address_to_label = future.result()
        
        for label, addrs in local_label_to_addresses.items():
            label_to_addresses[label].update(addrs)
        address_to_label.update(local_address_to_label)

for label in label_to_addresses:
    label_to_addresses[label] = list(label_to_addresses[label])

train_addresses = list(address_to_label.keys())
print(f"Unique normalized addresses: {len(train_addresses):,}")
print(f"Unique labels: {len(label_to_addresses):,}")

# Fallback strategy
label_counts = Counter(train_labels)
fallback_label = label_counts.most_common(1)[0][0] if label_counts else 0
print(f"Fallback label: {fallback_label}")

# Initialize address extractor
extractor = TurkishAddressExtractor(turkish_cities, turkish_districts)

# Create transformer matcher
print("\nCreating Transformer Turkish address matcher...")
start_time = time.time()

transformer_matcher = TransformerTurkishMatcher(
    train_addresses, address_to_label, extractor, fallback_label
)

matcher_creation_time = time.time() - start_time
print(f"Transformer matcher created in {matcher_creation_time:.2f} seconds")

# Validation phase
print("\nRunning validation...")
val_sample_size = min(500, len(val_addr))
val_indices = np.random.choice(len(val_addr), val_sample_size, replace=False)

val_predictions = []
val_true_labels = []
val_confidences = []
val_match_types = []

correct_count = 0
total_count = 0

for idx in tqdm(val_indices, desc="Validation"):
    addr = val_addr.iloc[idx]
    true_label = val_labels.iloc[idx]
    
    try:
        pred_label, confidence, match_type = transformer_matcher.match(addr)
        val_predictions.append(pred_label)
        val_true_labels.append(true_label)
        val_confidences.append(confidence)
        val_match_types.append(match_type)
        
        if pred_label == true_label:
            correct_count += 1
        total_count += 1
        
    except Exception as e:
        print(f"Error processing validation sample: {e}")
        val_predictions.append(fallback_label)
        val_true_labels.append(true_label)
        val_confidences.append(0.1)
        val_match_types.append("error")

val_accuracy = correct_count / total_count if total_count > 0 else 0
print(f"\nValidation Accuracy: {val_accuracy:.4f} ({val_accuracy*100:.2f}%)")
print(f"Average Validation Confidence: {np.mean(val_confidences):.3f}")

# Process test data
print("\nProcessing test data with Transformer GPU acceleration...")
test_start_time = time.time()

test_addresses = test_data['normalized'].fillna('').astype(str).tolist()

def process_test_batch(batch_addresses):
    batch_results = []
    for addr in batch_addresses:
        try:
            label, confidence, match_type = transformer_matcher.match(addr)
            batch_results.append((label, confidence, match_type))
        except Exception:
            batch_results.append((fallback_label, 0.1, "error"))
    return batch_results

test_batch_size = max(100, len(test_addresses) // N_THREADS)
test_batches = [test_addresses[i:i+test_batch_size] for i in range(0, len(test_addresses), test_batch_size)]

predicted_labels = []
confidence_scores = []
match_types = []

with ThreadPoolExecutor(max_workers=N_THREADS) as executor:
    batch_futures = [executor.submit(process_test_batch, batch) for batch in test_batches]
    
    for future in tqdm(as_completed(batch_futures), desc="Processing test data", total=len(batch_futures)):
        batch_results = future.result()
        for label, confidence, match_type in batch_results:
            predicted_labels.append(label)
            confidence_scores.append(confidence)
            match_types.append(match_type)

test_processing_time = time.time() - test_start_time
print(f"Test processing completed in {test_processing_time:.2f} seconds")
print(f"Processing speed: {len(test_data)/max(test_processing_time, 0.001):.2f} addresses/second")

# Results analysis
print("\nResults Analysis:")
print("=" * 60)

confidence_array = np.array(confidence_scores)
high_conf = np.sum(confidence_array > 0.7)
med_conf = np.sum((confidence_array >= 0.4) & (confidence_array <= 0.7))
low_conf = np.sum(confidence_array < 0.4)

print(f"Confidence Distribution:")
print(f"  High confidence (>0.7): {high_conf:,} ({high_conf/len(confidence_scores)*100:.1f}%)")
print(f"  Medium confidence (0.4-0.7): {med_conf:,} ({med_conf/len(confidence_scores)*100:.1f}%)")
print(f"  Low confidence (<0.4): {low_conf:,} ({low_conf/len(confidence_scores)*100:.1f}%)")
print(f"  Average confidence: {np.mean(confidence_scores):.3f}")

match_type_counts = Counter(match_types)
print(f"\nMatch Type Distribution:")
for match_type, count in match_type_counts.most_common():
    percentage = (count / len(match_types)) * 100
    print(f"  {match_type}: {count:,} ({percentage:.1f}%)")

# Save results
print("\nSaving results...")

try:
    output_data = pd.DataFrame({
        'id': original_test_ids,
        'label': predicted_labels
    })
    output_data.to_csv('labeled_test_transformer.csv', index=False)
    print("✓ Main results saved: labeled_test_transformer.csv")
    
    detailed_results = pd.DataFrame({
        'id': original_test_ids,
        'original_address': test_data['address'],
        'normalized_address': test_data['normalized'],
        'predicted_label': predicted_labels,
        'confidence': confidence_scores,
        'match_type': match_types
    })
    detailed_results.to_csv('labeled_test_transformer_detailed.csv', index=False)
    print("✓ Detailed results saved: labeled_test_transformer_detailed.csv")
    
except Exception as e:
    print(f"Error saving files: {e}")

# Performance summary
print("\n" + "="*80)
print("TRANSFORMER TURKISH ADDRESS MATCHING SYSTEM - PERFORMANCE SUMMARY")
print("="*80)

total_time = test_processing_time + matcher_creation_time
print(f"Total Processing Time: {total_time:.2f} seconds")
print(f"  - Matcher Creation: {matcher_creation_time:.2f} seconds")
print(f"  - Test Processing: {test_processing_time:.2f} seconds")
print(f"Processing Speed: {len(test_data)/max(test_processing_time, 0.001):.2f} addresses/second")
print(f"Validation Accuracy: {val_accuracy:.4f} ({val_accuracy*100:.2f}%)")
print(f"Average Confidence: {np.mean(confidence_scores):.3f}")

print(f"\nTransformer Features:")
print(f"• Turkish BERT model for semantic understanding")
print(f"• FAISS GPU-accelerated similarity search")
print(f"• Component-based indexing for precise matching")
print(f"• Ensemble scoring combining semantics and components")
print(f"• GPU-optimized batch processing")

memory_usage = psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024
gpu_memory = torch.cuda.memory_allocated() / 1024 / 1024 if torch.cuda.is_available() else 0
print(f"\nSystem Resources:")
print(f"  Memory Usage: {memory_usage:.1f} MB")
print(f"  GPU Memory: {gpu_memory:.1f} MB" if torch.cuda.is_available() else "  GPU: Not available")
print(f"  Threads Used: {N_THREADS}")

print("\nOutput Files Generated:")
print("• labeled_test_transformer.csv - Main submission file")
print("• labeled_test_transformer_detailed.csv - Detailed analysis")

print("="*80)
print("Transformer Turkish Address Matching System - Complete!")
print("="*80)

# Cleanup
print("\nPerforming cleanup...")
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
print("Cleanup completed!")