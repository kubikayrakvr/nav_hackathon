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
from transformers import AutoTokenizer, AutoModel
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

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

N_CORES = mp.cpu_count()
N_THREADS = min(32, N_CORES * 4)
print(f"Turkish Address Matching System - Hybrid Optimized Version")
print(f"CPU Cores: {N_CORES}, Using {N_THREADS} threads")

# Load data
print("\nLoading data...")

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

try:
    test_data = pd.read_csv("test_normalized_improved.csv")
    print(f"Test data loaded: {len(test_data):,} records")
    
    required_test_cols = ['id', 'address', 'normalized']
    missing_cols = [col for col in required_test_cols if col not in test_data.columns]
    if missing_cols:
        print(f"Missing columns in test data: {missing_cols}")
        exit()
    
    original_test_ids = test_data['id'].copy()
    
except FileNotFoundError:
    print("test_normalized_improved.csv not found!")
    exit()

# Turkish geographic data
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
train_mask = (
    train_addr.notna() & 
    (train_addr.str.len() > 3) & 
    (train_addr != '') &
    train_labels.notna()
)
train_addr = train_addr[train_mask]
train_labels = train_labels[train_mask]

val_mask = (
    val_addr.notna() & 
    (val_addr.str.len() > 3) & 
    (val_addr != '') &
    val_labels.notna()
)
val_addr = val_addr[val_mask]
val_labels = val_labels[val_mask]

test_data['normalized'] = test_data['normalized'].fillna('')
test_data.loc[test_data['normalized'].str.len() <= 3, 'normalized'] = ''

# Enhanced Turkish Address Component Extraction
class TurkishAddressExtractor:
    """Advanced Turkish address component extractor"""
    
    def __init__(self, cities, districts):
        self.cities = set(cities)
        self.districts = set(districts)
        
        self.component_patterns = {
            'mahalle': ['mahalle', 'mah', 'mh'],
            'sokak': ['sokak', 'sok', 'sk'],
            'cadde': ['cadde', 'cad', 'cd'],
            'bulvar': ['bulvar', 'bulv', 'blv'],
            'apartman': ['apartman', 'apt'],
            'sitesi': ['sitesi', 'site'],
            'blok': ['blok', 'blk'],
            'kat': ['kat', 'k'],
            'daire': ['daire', 'dair', 'da']
        }
        
        self.postal_code_pattern = re.compile(r'\b\d{5}\b')
        self.number_pattern = re.compile(r'\b\d+(?:/\d+)?\b')
        
    def extract_components(self, address):
        if not address or not isinstance(address, str):
            return self._empty_components()
            
        address = address.lower().strip()
        words = address.split()
        
        components = {
            'mahalle': None, 'sokak': None, 'cadde': None, 'bulvar': None,
            'apartman': None, 'sitesi': None, 'blok': None,
            'numbers': [], 'district': None, 'city': None,
            'postal_code': None, 'tokens': words, 'length': len(address)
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
        
        # Extract components with context
        for i, word in enumerate(words):
            word_clean = re.sub(r'[^\w]', '', word)
            
            # Component matching with context
            for comp_type, patterns in self.component_patterns.items():
                if any(pattern == word_clean for pattern in patterns):
                    if i > 0 and len(words[i-1]) > 2:
                        components[comp_type] = words[i-1]
                    elif i + 1 < len(words) and len(words[i+1]) > 2:
                        components[comp_type] = words[i+1]
            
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

# Hybrid Turkish Address Matcher - Focused on practical effectiveness
class HybridTurkishMatcher:
    """Hybrid Turkish address matcher combining multiple techniques"""
    
    def __init__(self, train_addresses, address_to_label, extractor, fallback_label):
        self.train_addresses = train_addresses
        self.address_to_label = address_to_label
        self.extractor = extractor
        self.fallback_label = fallback_label
        
        # Build comprehensive indices
        print("Building comprehensive indices...")
        self._build_indices()
        
        # Build TF-IDF for fuzzy matching
        print("Building TF-IDF matrix...")
        self._build_tfidf()
        
        print(f"Hybrid matcher initialized with {len(train_addresses):,} addresses")
    
    def _build_indices(self):
        """Build comprehensive component indices"""
        self.component_indices = {
            'mahalle': defaultdict(list),
            'sokak': defaultdict(list),
            'cadde': defaultdict(list),
            'bulvar': defaultdict(list),
            'number': defaultdict(list),
            'city': defaultdict(list),
            'district': defaultdict(list),
            'postal_code': defaultdict(list),
            'token': defaultdict(list)
        }
        
        for addr in tqdm(self.train_addresses, desc="Building indices"):
            components = self.extractor.extract_components(addr)
            label = self.address_to_label[addr]
            
            # Index all components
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
            
            # Index meaningful tokens
            for token in components['tokens']:
                if len(token) > 2 and not token.isdigit():
                    self.component_indices['token'][token].append((addr, label))
    
    def _build_tfidf(self):
        """Build TF-IDF for text similarity"""
        sample_size = min(20000, len(self.train_addresses))
        self.tfidf_addresses = self.train_addresses[:sample_size]
        
        self.tfidf = TfidfVectorizer(
            analyzer='char_wb',
            ngram_range=(2, 4),
            min_df=2,
            max_df=0.9,
            lowercase=True,
            max_features=10000
        )
        
        self.tfidf_matrix = self.tfidf.fit_transform(self.tfidf_addresses)
        self.addr_to_tfidf_idx = {addr: i for i, addr in enumerate(self.tfidf_addresses)}
    
    def _get_candidates(self, test_components, test_address):
        """Get multiple types of candidates"""
        candidate_scores = defaultdict(float)
        
        # Component-based candidates
        component_weights = {
            'postal_code': 1.0, 'mahalle': 0.9, 'sokak': 0.85, 
            'cadde': 0.8, 'bulvar': 0.75, 'city': 0.7, 'district': 0.65
        }
        
        for comp_type, weight in component_weights.items():
            comp_value = test_components.get(comp_type)
            if comp_value:
                candidates = self.component_indices[comp_type].get(comp_value, [])
                for addr, label in candidates[:20]:
                    candidate_scores[(addr, label)] += weight
        
        # Number-based candidates
        for num in test_components['numbers'][:2]:
            candidates = self.component_indices['number'].get(str(num), [])
            for addr, label in candidates[:15]:
                candidate_scores[(addr, label)] += 0.5
        
        # Token-based candidates (fallback)
        if len(candidate_scores) < 10:
            for token in test_components['tokens']:
                if len(token) > 3 and not token.isdigit():
                    candidates = self.component_indices['token'].get(token, [])
                    for addr, label in candidates[:10]:
                        candidate_scores[(addr, label)] += 0.3
        
        # TF-IDF similarity (fallback)
        if len(candidate_scores) < 5:
            try:
                test_vec = self.tfidf.transform([test_address])
                similarities = cosine_similarity(test_vec, self.tfidf_matrix)[0]
                top_indices = np.argsort(similarities)[-10:][::-1]
                
                for idx in top_indices:
                    if similarities[idx] > 0.3:
                        addr = self.tfidf_addresses[idx]
                        if addr in self.address_to_label:
                            label = self.address_to_label[addr]
                            candidate_scores[(addr, label)] = max(
                                candidate_scores.get((addr, label), 0), 
                                similarities[idx]
                            )
            except:
                pass
        
        return candidate_scores
    
    def _calculate_similarity(self, addr1, addr2, comp1, comp2):
        """Calculate comprehensive similarity score"""
        scores = {}
        
        # String similarity
        scores['levenshtein'] = 1 - (Levenshtein.distance(addr1, addr2) / max(len(addr1), len(addr2), 1))
        scores['token_set'] = fuzz.token_set_ratio(addr1, addr2) / 100
        scores['partial'] = fuzz.partial_ratio(addr1, addr2) / 100
        
        # Component similarity
        comp_score = 0
        key_comps = ['mahalle', 'sokak', 'cadde', 'bulvar', 'city', 'district']
        for comp in key_comps:
            val1 = comp1.get(comp)
            val2 = comp2.get(comp)
            if val1 and val2:
                if val1 == val2:
                    comp_score += 0.15
                elif fuzz.ratio(val1, val2) > 80:
                    comp_score += 0.1
        
        # Number overlap
        nums1 = set(str(x) for x in comp1['numbers'][:3])
        nums2 = set(str(x) for x in comp2['numbers'][:3])
        num_overlap = len(nums1 & nums2) * 0.07
        
        scores['components'] = comp_score + num_overlap
        
        # Weighted ensemble
        weights = {
            'token_set': 0.35, 'partial': 0.25, 'components': 0.25, 'levenshtein': 0.15
        }
        
        final_score = sum(scores[metric] * weight for metric, weight in weights.items())
        return min(0.99, final_score)
    
    def match(self, test_address):
        """Main matching function"""
        if not test_address or len(str(test_address).strip()) <= 3:
            return self.fallback_label, 0.1, "empty"
        
        test_address = str(test_address).strip()
        
        # 1. Exact match
        if test_address in self.address_to_label:
            return self.address_to_label[test_address], 0.99, "exact"
        
        # 2. Extract components
        test_components = self.extractor.extract_components(test_address)
        
        # 3. Get candidates
        candidate_scores = self._get_candidates(test_components, test_address)
        
        if not candidate_scores:
            return self.fallback_label, 0.15, "no_candidates"
        
        # 4. Evaluate top candidates
        top_candidates = sorted(candidate_scores.items(), key=lambda x: x[1], reverse=True)[:25]
        best_score = 0
        best_label = self.fallback_label
        best_match_type = "low_confidence"
        
        for (candidate_addr, candidate_label), comp_score in top_candidates:
            candidate_components = self.extractor.extract_components(candidate_addr)
            
            similarity_score = self._calculate_similarity(
                test_address, candidate_addr, test_components, candidate_components
            )
            
            # Combined score
            combined_score = (comp_score * 0.4) + (similarity_score * 0.6)
            
            if combined_score > best_score:
                best_score = combined_score
                best_label = candidate_label
                best_match_type = "component_based"
        
        # Confidence calculation
        if best_score > 0.7:
            confidence = min(0.95, best_score * 0.9)
            match_type = "high_confidence"
        elif best_score > 0.5:
            confidence = best_score * 0.8
            match_type = "medium_confidence"
        else:
            confidence = best_score * 0.6
            match_type = "low_confidence"
        
        return best_label, confidence, match_type

# Build address clusters
print("\nBuilding address clusters...")
label_to_addresses = defaultdict(set)
address_to_label = {}

for addr, label in tqdm(zip(train_addr, train_labels), desc="Building address map", total=len(train_addr)):
    normalized_addr = str(addr).strip()
    if normalized_addr and len(normalized_addr) > 3:
        label_to_addresses[label].add(normalized_addr)
        address_to_label[normalized_addr] = label

train_addresses = list(address_to_label.keys())
print(f"Unique addresses: {len(train_addresses):,}")
print(f"Unique labels: {len(label_to_addresses):,}")

# Fallback strategy
label_counts = Counter(train_labels)
fallback_label = label_counts.most_common(1)[0][0] if label_counts else 0
print(f"Fallback label: {fallback_label}")

# Initialize
extractor = TurkishAddressExtractor(turkish_cities, turkish_districts)

# Create matcher
print("\nCreating Hybrid Turkish address matcher...")
start_time = time.time()

hybrid_matcher = HybridTurkishMatcher(
    train_addresses, address_to_label, extractor, fallback_label
)

matcher_creation_time = time.time() - start_time
print(f"Hybrid matcher created in {matcher_creation_time:.2f} seconds")

# Enhanced validation
print("\nRunning comprehensive validation...")
val_sample_size = min(1000, len(val_addr))
val_indices = np.random.choice(len(val_addr), val_sample_size, replace=False)

val_results = []
correct_count = 0

for idx in tqdm(val_indices, desc="Validation"):
    addr = val_addr.iloc[idx]
    true_label = val_labels.iloc[idx]
    
    try:
        pred_label, confidence, match_type = hybrid_matcher.match(addr)
        is_correct = pred_label == true_label
        if is_correct:
            correct_count += 1
        val_results.append((addr, true_label, pred_label, confidence, match_type, is_correct))
    except Exception as e:
        val_results.append((addr, true_label, fallback_label, 0.1, "error", False))

val_accuracy = correct_count / len(val_results) if val_results else 0
print(f"\nValidation Accuracy: {val_accuracy:.4f} ({val_accuracy*100:.2f}%)")

# Analyze results
if val_results:
    results_df = pd.DataFrame(val_results, columns=['address', 'true_label', 'pred_label', 'confidence', 'match_type', 'correct'])
    match_type_stats = results_df.groupby('match_type').agg({
        'correct': ['count', 'mean'],
        'confidence': 'mean'
    }).round(3)
    
    print("\nMatch Type Statistics:")
    print(match_type_stats)

# Process test data
print("\nProcessing test data...")
test_start_time = time.time()

test_addresses = test_data['normalized'].fillna('').astype(str).tolist()

predicted_labels = []
confidence_scores = []
match_types = []

for addr in tqdm(test_addresses, desc="Processing test addresses"):
    try:
        label, confidence, match_type = hybrid_matcher.match(addr)
        predicted_labels.append(label)
        confidence_scores.append(confidence)
        match_types.append(match_type)
    except Exception:
        predicted_labels.append(fallback_label)
        confidence_scores.append(0.1)
        match_types.append("error")

test_processing_time = time.time() - test_start_time
print(f"Test processing completed in {test_processing_time:.2f} seconds")

# Save results
print("\nSaving results...")
output_data = pd.DataFrame({
    'id': original_test_ids,
    'label': predicted_labels
})
output_data.to_csv('labeled_test_hybrid.csv', index=False)
print("✓ Results saved: labeled_test_hybrid.csv")

# Performance summary
print("\n" + "="*80)
print("HYBRID TURKISH ADDRESS MATCHING SYSTEM - PERFORMANCE SUMMARY")
print("="*80)
print(f"Validation Accuracy: {val_accuracy:.4f} ({val_accuracy*100:.2f}%)")
print(f"Processing Time: {test_processing_time:.2f} seconds")
print(f"Addresses Processed: {len(test_data):,}")
print(f"Processing Speed: {len(test_data)/max(test_processing_time, 0.001):.2f} addresses/second")

print(f"\nKey Features:")
print(f"• Comprehensive component-based indexing")
print(f"• Multi-level fuzzy matching")
print(f"• TF-IDF similarity fallback")
print(f"• Turkish-specific component extraction")
print(f"• Confidence-based scoring")

print("="*80)
print("Hybrid Turkish Address Matching System - Complete!")
print("="*80)