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
import psutil
import Levenshtein
from rapidfuzz import fuzz, process
import jellyfish
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

warnings.filterwarnings('ignore')

# Set up multiprocessing
N_CORES = mp.cpu_count()
N_THREADS = min(32, N_CORES * 4)
print(f"Turkish Address Matching System - Geographic Enhanced Version")
print(f"CPU Cores: {N_CORES}, Using {N_THREADS} threads")

# Load data
print("\nLoading data...")

try:
    train_data = pd.read_csv("train_normalized_improved.csv")
    print(f"Train data loaded: {len(train_data):,} records")
except FileNotFoundError:
    print("train_normalized_improved.csv not found!")
    exit()

try:
    test_data = pd.read_csv("test_normalized_improved.csv")
    print(f"Test data loaded: {len(test_data):,} records")
    original_test_ids = test_data['id'].copy()
except FileNotFoundError:
    print("test_normalized_improved.csv not found!")
    exit()

# Load geographic data
print("\nLoading geographic data...")
try:
    cities_df = pd.read_csv("address_dataset/iller.csv")
    districts_df = pd.read_csv("address_dataset/ilceler.csv")
    neighborhoods_df = pd.read_csv("address_dataset/mahalleler.csv")
    
    # Normalize geographic data
    cities_df['ilAdi_normalized'] = cities_df['ilAdi'].str.lower().str.replace(r'[^a-z0-9\s]', '', regex=True).str.replace(r'\s+', ' ', regex=True).str.strip()
    districts_df['ilceAdi_normalized'] = districts_df['ilceAdi'].str.lower().str.replace(r'[^a-z0-9\s]', '', regex=True).str.replace(r'\s+', ' ', regex=True).str.strip()
    neighborhoods_df['mahalleAdi_normalized'] = neighborhoods_df['mahalleAdi'].str.lower().str.replace(r'[^a-z0-9\s]', '', regex=True).str.replace(r'\s+', ' ', regex=True).str.strip()
    
    # Create lookup dictionaries
    city_lookup = {row['ilAdi_normalized']: row['ilAdi'] for _, row in cities_df.iterrows()}
    district_lookup = {row['ilceAdi_normalized']: row['ilceAdi'] for _, row in districts_df.iterrows()}
    neighborhood_lookup = {row['mahalleAdi_normalized']: row['mahalleAdi'] for _, row in neighborhoods_df.iterrows()}
    
    # Create sets for fast lookup
    city_set = set(city_lookup.keys())
    district_set = set(district_lookup.keys())
    neighborhood_set = set(neighborhood_lookup.keys())
    
    print(f"Loaded {len(city_set)} cities, {len(district_set)} districts, {len(neighborhood_set)} neighborhoods")
    
except FileNotFoundError:
    print("Geographic data files not found!")
    city_set, district_set, neighborhood_set = set(), set(), set()
    city_lookup, district_lookup, neighborhood_lookup = {}, {}, {}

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

# Enhanced Turkish Address Component Extraction with Geographic Data
class TurkishAddressExtractor:
    """Advanced Turkish address component extractor with geographic data"""
    
    def __init__(self, city_set, district_set, neighborhood_set):
        self.city_set = city_set
        self.district_set = district_set
        self.neighborhood_set = neighborhood_set
        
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
            'numbers': [], 'district': None, 'city': None, 'neighborhood': None,
            'postal_code': None, 'tokens': words, 'length': len(address),
            'geographic_components': []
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
        
        # Extract geographic components using the provided datasets
        self._extract_geographic_components(address, components)
        
        # Extract other components with context
        for i, word in enumerate(words):
            word_clean = re.sub(r'[^\w]', '', word)
            
            # Component matching with context
            for comp_type, patterns in self.component_patterns.items():
                if any(pattern == word_clean for pattern in patterns):
                    if i > 0 and len(words[i-1]) > 2:
                        components[comp_type] = words[i-1]
                    elif i + 1 < len(words) and len(words[i+1]) > 2:
                        components[comp_type] = words[i+1]
        
        return components
    
    def _extract_geographic_components(self, address, components):
        """Extract geographic components using the provided datasets"""
        # Check for cities
        for city in self.city_set:
            if city in address:
                components['city'] = city
                components['geographic_components'].append(('city', city))
                break
        
        # Check for districts
        for district in self.district_set:
            if district in address:
                components['district'] = district
                components['geographic_components'].append(('district', district))
                break
        
        # Check for neighborhoods
        for neighborhood in self.neighborhood_set:
            if neighborhood in address:
                components['neighborhood'] = neighborhood
                components['geographic_components'].append(('neighborhood', neighborhood))
                break
    
    def _empty_components(self):
        return {
            'mahalle': None, 'sokak': None, 'cadde': None, 'bulvar': None,
            'apartman': None, 'sitesi': None, 'blok': None, 'numbers': [],
            'district': None, 'city': None, 'neighborhood': None, 'postal_code': None,
            'tokens': [], 'length': 0, 'geographic_components': []
        }

# Enhanced Turkish Address Matcher with Geographic Focus
class GeographicTurkishMatcher:
    """Turkish address matcher with enhanced geographic component matching"""
    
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
        
        print(f"Geographic matcher initialized with {len(train_addresses):,} addresses")
    
    def _build_indices(self):
        """Build comprehensive component indices with geographic focus"""
        self.component_indices = {
            'mahalle': defaultdict(list),
            'sokak': defaultdict(list),
            'cadde': defaultdict(list),
            'bulvar': defaultdict(list),
            'number': defaultdict(list),
            'city': defaultdict(list),
            'district': defaultdict(list),
            'neighborhood': defaultdict(list),
            'postal_code': defaultdict(list),
            'token': defaultdict(list)
        }
        
        for addr in tqdm(self.train_addresses, desc="Building indices"):
            components = self.extractor.extract_components(addr)
            label = self.address_to_label[addr]
            
            # Index all components with geographic focus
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
            if components['neighborhood']:
                self.component_indices['neighborhood'][components['neighborhood']].append((addr, label))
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
        """Get multiple types of candidates with geographic priority"""
        candidate_scores = defaultdict(float)
        
        # Component-based candidates with geographic priority
        component_weights = {
            'postal_code': 1.0, 'neighborhood': 0.95, 'mahalle': 0.9, 
            'sokak': 0.85, 'cadde': 0.8, 'bulvar': 0.75, 
            'city': 0.7, 'district': 0.65
        }
        
        for comp_type, weight in component_weights.items():
            comp_value = test_components.get(comp_type)
            if comp_value:
                candidates = self.component_indices[comp_type].get(comp_value, [])
                for addr, label in candidates[:25]:  # Increased candidate count
                    candidate_scores[(addr, label)] += weight
        
        # Number-based candidates
        for num in test_components['numbers'][:2]:
            candidates = self.component_indices['number'].get(str(num), [])
            for addr, label in candidates[:15]:
                candidate_scores[(addr, label)] += 0.5
        
        # Token-based candidates (fallback)
        if len(candidate_scores) < 15:
            for token in test_components['tokens']:
                if len(token) > 3 and not token.isdigit():
                    candidates = self.component_indices['token'].get(token, [])
                    for addr, label in candidates[:10]:
                        candidate_scores[(addr, label)] += 0.3
        
        # TF-IDF similarity (fallback)
        if len(candidate_scores) < 10:
            try:
                test_vec = self.tfidf.transform([test_address])
                similarities = cosine_similarity(test_vec, self.tfidf_matrix)[0]
                top_indices = np.argsort(similarities)[-15:][::-1]
                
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
        """Calculate comprehensive similarity score with geographic focus"""
        scores = {}
        
        # String similarity
        scores['levenshtein'] = 1 - (Levenshtein.distance(addr1, addr2) / max(len(addr1), len(addr2), 1))
        scores['token_set'] = fuzz.token_set_ratio(addr1, addr2) / 100
        scores['partial'] = fuzz.partial_ratio(addr1, addr2) / 100
        
        # Component similarity with geographic focus
        comp_score = 0
        key_comps = ['neighborhood', 'mahalle', 'sokak', 'cadde', 'bulvar', 'city', 'district']
        for comp in key_comps:
            val1 = comp1.get(comp)
            val2 = comp2.get(comp)
            if val1 and val2:
                if val1 == val2:
                    comp_score += 0.2  # Increased weight for exact matches
                elif fuzz.ratio(val1, val2) > 80:
                    comp_score += 0.15
        
        # Number overlap
        nums1 = set(str(x) for x in comp1['numbers'][:3])
        nums2 = set(str(x) for x in comp2['numbers'][:3])
        num_overlap = len(nums1 & nums2) * 0.1  # Increased weight for number matches
        
        # Geographic component overlap
        geo1 = set(comp for comp_type, comp in comp1.get('geographic_components', []))
        geo2 = set(comp for comp_type, comp in comp2.get('geographic_components', []))
        geo_overlap = len(geo1 & geo2) * 0.15  # Weight for geographic matches
        
        scores['components'] = comp_score + num_overlap + geo_overlap
        
        # Weighted ensemble with increased focus on components
        weights = {
            'token_set': 0.3, 'partial': 0.2, 'components': 0.4, 'levenshtein': 0.1
        }
        
        final_score = sum(scores[metric] * weight for metric, weight in weights.items())
        return min(0.99, final_score)
    
    def match(self, test_address):
        """Main matching function with enhanced exact matching"""
        if not test_address or len(str(test_address).strip()) <= 3:
            return self.fallback_label, 0.1, "empty"
        
        test_address = str(test_address).strip()
        
        # 1. Exact match (highest priority)
        if test_address in self.address_to_label:
            return self.address_to_label[test_address], 0.99, "exact"
        
        # 2. Extract components
        test_components = self.extractor.extract_components(test_address)
        
        # 3. Get candidates
        candidate_scores = self._get_candidates(test_components, test_address)
        
        if not candidate_scores:
            return self.fallback_label, 0.15, "no_candidates"
        
        # 4. Evaluate top candidates
        top_candidates = sorted(candidate_scores.items(), key=lambda x: x[1], reverse=True)[:30]  # More candidates
        best_score = 0
        best_label = self.fallback_label
        best_match_type = "low_confidence"
        best_candidate_addr = ""
        
        for (candidate_addr, candidate_label), comp_score in top_candidates:
            candidate_components = self.extractor.extract_components(candidate_addr)
            
            similarity_score = self._calculate_similarity(
                test_address, candidate_addr, test_components, candidate_components
            )
            
            # Combined score with more weight to similarity
            combined_score = (comp_score * 0.3) + (similarity_score * 0.7)
            
            if combined_score > best_score:
                best_score = combined_score
                best_label = candidate_label
                best_match_type = "component_based"
                best_candidate_addr = candidate_addr
        
        # Confidence calculation with stricter thresholds
        if best_score > 0.8:
            confidence = min(0.98, best_score * 0.95)
            match_type = "high_confidence"
        elif best_score > 0.6:
            confidence = best_score * 0.85
            match_type = "medium_confidence"
        else:
            confidence = best_score * 0.7
            match_type = "low_confidence"
        
        # Special case: if we have a high geographic match but lower overall score
        if match_type in ["medium_confidence", "low_confidence"]:
            test_geo = set(comp for comp_type, comp in test_components.get('geographic_components', []))
            candidate_geo = set(comp for comp_type, comp in self.extractor.extract_components(best_candidate_addr).get('geographic_components', []))
            geo_overlap = len(test_geo & candidate_geo)
            
            if geo_overlap >= 2:  # At least 2 geographic components match
                confidence = min(0.9, confidence + 0.2)
                match_type = "geographic_match"
        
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
extractor = TurkishAddressExtractor(city_set, district_set, neighborhood_set)

# Create matcher
print("\nCreating Geographic Turkish address matcher...")
start_time = time.time()

geographic_matcher = GeographicTurkishMatcher(
    train_addresses, address_to_label, extractor, fallback_label
)

matcher_creation_time = time.time() - start_time
print(f"Geographic matcher created in {matcher_creation_time:.2f} seconds")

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
        pred_label, confidence, match_type = geographic_matcher.match(addr)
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
        label, confidence, match_type = geographic_matcher.match(addr)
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
output_data.to_csv('labeled_test_geographic.csv', index=False)
print("✓ Results saved: labeled_test_geographic.csv")

# Performance summary
print("\n" + "="*80)
print("GEOGRAPHIC TURKISH ADDRESS MATCHING SYSTEM - PERFORMANCE SUMMARY")
print("="*80)
print(f"Validation Accuracy: {val_accuracy:.4f} ({val_accuracy*100:.2f}%)")
print(f"Processing Time: {test_processing_time:.2f} seconds")
print(f"Addresses Processed: {len(test_data):,}")
print(f"Processing Speed: {len(test_data)/max(test_processing_time, 0.001):.2f} addresses/second")

print(f"\nKey Features:")
print(f"• Enhanced geographic component extraction")
print(f"• Improved exact matching prioritization")
print(f"• Geographic data integration (cities, districts, neighborhoods)")
print(f"• Stricter confidence thresholds")
print(f"• Geographic component bonus scoring")

print("="*80)
print("Geographic Turkish Address Matching System - Complete!")
print("="*80)