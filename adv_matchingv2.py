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
from fuzzywuzzy import process as fuzzy_process
from fuzzywuzzy import fuzz as fuzzy_fuzz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
import Levenshtein
from rapidfuzz import fuzz, process
import jellyfish

warnings.filterwarnings('ignore')

# MAX PERFORMANCE: Use all available CPU cores
N_CORES = mp.cpu_count()
N_THREADS = min(32, N_CORES * 2)
print(f"Turkish Address Matching System - Optimized Balanced Version")
print(f"CPU Cores: {N_CORES}, Using {N_THREADS} threads for maximum throughput")

torch.set_num_threads(N_CORES)
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

# Load improved normalized data with validation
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
    print("train_normalized_improved.csv not found! Run improved Part 1 first.")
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
    print("test_normalized_improved.csv not found! Run improved Part 1 first.")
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
print("\nCreating validation set for hyperparameter tuning...")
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

# Replace the entire OptimizedTurkishMatcher class with this improved version
class OptimizedTurkishMatcher:
    """Completely redesigned Turkish address matcher with better component matching"""
    
    def __init__(self, train_addresses, address_to_label, extractor, fallback_label):
        self.train_addresses = train_addresses
        self.address_to_label = address_to_label
        self.extractor = extractor
        self.fallback_label = fallback_label
        
        # Build comprehensive component indices
        print("Building comprehensive component indices...")
        self._build_comprehensive_indices()
        
        # Build better TF-IDF with Turkish optimization
        print("Building enhanced TF-IDF matrices...")
        self._build_enhanced_tfidf()
        
        print(f"Enhanced matcher initialized with {len(train_addresses):,} addresses")
    
    def _build_comprehensive_indices(self):
        """Build comprehensive component-based indices"""
        self.component_indices = {
            'mahalle': defaultdict(list),
            'sokak': defaultdict(list),
            'cadde': defaultdict(list),
            'bulvar': defaultdict(list),
            'number': defaultdict(list),
            'building': defaultdict(list),
            'city': defaultdict(list),
            'district': defaultdict(list),
            'token': defaultdict(list),
            'postal_code': defaultdict(list)
        }
        
        # Process all addresses for comprehensive indexing
        for addr in tqdm(self.train_addresses, desc="Building comprehensive indices"):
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
            
            for num in components['numbers'][:5]:
                self.component_indices['number'][num].append((addr, label))
            
            if components['apartman']:
                self.component_indices['building'][components['apartman']].append((addr, label))
            if components['sitesi']:
                self.component_indices['building'][components['sitesi']].append((addr, label))
            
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
        
        print("Component indices built:")
        for comp_type, index in self.component_indices.items():
            print(f"  {comp_type}: {len(index)} entries")
    
    def _build_enhanced_tfidf(self):
        """Build enhanced TF-IDF with better Turkish handling"""
        # Use all addresses for TF-IDF to improve coverage
        self.tfidf_addresses = self.train_addresses[:30000]  # Reasonable limit
        
        # Character n-gram TF-IDF works better for Turkish
        self.tfidf = TfidfVectorizer(
            analyzer='char_wb',
            ngram_range=(3, 5),
            min_df=2,
            max_df=0.95,
            lowercase=True,
            max_features=15000
        )
        
        self.tfidf_matrix = self.tfidf.fit_transform(self.tfidf_addresses)
        self.addr_to_tfidf_idx = {addr: i for i, addr in enumerate(self.tfidf_addresses)}
        
        print(f"TF-IDF matrix built: {self.tfidf_matrix.shape}")
    
    def _get_candidates_from_components(self, test_components):
        """Get candidates based on component matching with priority"""
        candidate_scores = defaultdict(float)
        candidate_sources = defaultdict(set)
        
        # Component weights (adjusted based on Turkish address structure)
        component_weights = {
            'postal_code': 1.0,    # Highest confidence
            'mahalle': 0.9,
            'sokak': 0.85,
            'cadde': 0.8,
            'bulvar': 0.75,
            'city': 0.7,
            'district': 0.65,
            'building': 0.6,
            'number': 0.5,
            'token': 0.3
        }
        
        # Check each component type
        for comp_type, weight in component_weights.items():
            comp_value = None
            
            if comp_type == 'number':
                # Use first 2 numbers only
                for num in test_components['numbers'][:2]:
                    candidates = self.component_indices['number'].get(num, [])
                    for addr, label in candidates[:20]:  # Limit candidates
                        candidate_scores[(addr, label)] += weight
                        candidate_sources[(addr, label)].add(f"number_{num}")
            else:
                # Get component value
                if comp_type in test_components:
                    comp_value = test_components[comp_type]
                elif comp_type == 'building':
                    # Check both apartman and sitesi
                    for building_type in ['apartman', 'sitesi']:
                        comp_value = test_components.get(building_type)
                        if comp_value:
                            candidates = self.component_indices['building'].get(comp_value, [])
                            for addr, label in candidates[:15]:
                                candidate_scores[(addr, label)] += weight * 0.8
                                candidate_sources[(addr, label)].add(f"building_{building_type}")
                
                if comp_value and comp_type != 'building':
                    candidates = self.component_indices[comp_type].get(comp_value, [])
                    for addr, label in candidates[:25]:
                        candidate_scores[(addr, label)] += weight
                        candidate_sources[(addr, label)].add(comp_type)
        
        return candidate_scores, candidate_sources
    
    def _calculate_similarity_score(self, test_addr, candidate_addr, test_components, candidate_components):
        """Calculate comprehensive similarity score"""
        scores = {}
        
        # 1. String similarity metrics
        scores['levenshtein'] = 1 - (Levenshtein.distance(test_addr, candidate_addr) / max(len(test_addr), len(candidate_addr)))
        scores['token_set'] = fuzz.token_set_ratio(test_addr, candidate_addr) / 100
        scores['partial_ratio'] = fuzz.partial_ratio(test_addr, candidate_addr) / 100
        
        # 2. TF-IDF similarity
        tfidf_score = 0.0
        if candidate_addr in self.addr_to_tfidf_idx:
            try:
                test_vec = self.tfidf.transform([test_addr])
                candidate_idx = self.addr_to_tfidf_idx[candidate_addr]
                candidate_vec = self.tfidf_matrix[candidate_idx]
                tfidf_score = cosine_similarity(test_vec, candidate_vec)[0, 0]
            except:
                pass
        scores['tfidf'] = tfidf_score
        
        # 3. Component matching score
        component_score = 0.0
        component_matches = 0
        total_components = 0
        
        # Check key component matches
        key_components = ['mahalle', 'sokak', 'cadde', 'bulvar', 'city', 'district']
        for comp in key_components:
            test_val = test_components.get(comp)
            candidate_val = candidate_components.get(comp)
            if test_val and candidate_val:
                total_components += 1
                if test_val == candidate_val:
                    component_matches += 1
                    component_score += 0.15
                elif fuzz.ratio(test_val, candidate_val) > 80:
                    component_score += 0.1
        
        # Number matching
        test_numbers = set(test_components.get('numbers', [])[:3])
        candidate_numbers = set(candidate_components.get('numbers', [])[:3])
        if test_numbers and candidate_numbers:
            number_overlap = len(test_numbers & candidate_numbers)
            component_score += min(0.2, number_overlap * 0.07)
        
        scores['components'] = component_score
        
        # 4. Length similarity
        len_diff = abs(len(test_addr) - len(candidate_addr))
        max_len = max(len(test_addr), len(candidate_addr))
        scores['length'] = 1 - (len_diff / max_len) if max_len > 0 else 0
        
        # Weighted ensemble score (optimized for Turkish addresses)
        weights = {
            'token_set': 0.25,      # Most important for Turkish
            'partial_ratio': 0.20,  # Good for partial matches
            'components': 0.20,     # Component matching
            'levenshtein': 0.15,    # Overall similarity
            'tfidf': 0.10,          # Semantic similarity
            'length': 0.10          # Length similarity
        }
        
        final_score = sum(scores[metric] * weight for metric, weight in weights.items())
        return min(1.0, final_score), scores
    
    def match(self, test_address):
        """Enhanced matching with better candidate selection and scoring"""
        if not test_address or len(str(test_address).strip()) <= 3:
            return self.fallback_label, 0.1, "empty"
        
        test_address = str(test_address).strip()
        
        # 1. Exact match (highest priority)
        if test_address in self.address_to_label:
            return self.address_to_label[test_address], 0.99, "exact"
        
        # 2. Extract components from test address
        test_components = self.extractor.extract_components(test_address)
        
        # 3. Get candidates based on component matching
        candidate_scores, candidate_sources = self._get_candidates_from_components(test_components)
        
        # 4. If no component-based candidates, use fuzzy search as fallback
        if not candidate_scores:
            try:
                fuzzy_candidates = process.extract(
                    test_address,
                    self.train_addresses[:5000],
                    scorer=fuzz.token_set_ratio,
                    limit=20,
                    score_cutoff=40
                )
                for candidate, score, _ in fuzzy_candidates:
                    if candidate in self.address_to_label:
                        label = self.address_to_label[candidate]
                        candidate_scores[(candidate, label)] = score / 100
            except:
                pass
        
        if not candidate_scores:
            return self.fallback_label, 0.15, "no_candidates"
        
        # 5. Evaluate top candidates with comprehensive scoring
        top_candidates = sorted(candidate_scores.items(), key=lambda x: x[1], reverse=True)[:30]
        final_scores = {}
        
        for (candidate_addr, candidate_label), component_score in top_candidates:
            # Skip if we've already processed this label with a better candidate
            if candidate_label in final_scores and final_scores[candidate_label][0] > component_score:
                continue
            
            # Get candidate components
            candidate_components = self.extractor.extract_components(candidate_addr)
            
            # Calculate comprehensive similarity score
            similarity_score, detail_scores = self._calculate_similarity_score(
                test_address, candidate_addr, test_components, candidate_components
            )
            
            # Combine component score with similarity score
            combined_score = (component_score * 0.4) + (similarity_score * 0.6)
            final_scores[candidate_label] = (combined_score, candidate_addr, detail_scores)
        
        # 6. Select best match with confidence threshold
        if final_scores:
            best_label = max(final_scores, key=lambda k: final_scores[k][0])
            best_score, best_addr, detail_scores = final_scores[best_label]
            
            # Dynamic confidence threshold
            if best_score > 0.65:
                confidence = min(0.95, best_score * 0.9)
                match_type = "component_based"
                
                # Check if this is a high-quality match
                if detail_scores['token_set'] > 0.85 and detail_scores['components'] > 0.2:
                    confidence = min(0.98, confidence + 0.1)
                    match_type = "high_confidence"
                
                return best_label, confidence, match_type
        
        # 7. Final fallback
        return self.fallback_label, 0.2, "fallback"
# Replace the section starting from line 470 with this corrected code:

# Add this code right after the data cleaning section (around line 455)

# Enhanced Turkish Address Component Extraction
class TurkishAddressExtractor:
    """Advanced Turkish address component extractor for normalized addresses"""
    
    def __init__(self, cities, districts):
        self.cities = set(cities)
        self.districts = set(districts)
        
        # Extended Turkish address patterns based on normalized format
        self.component_patterns = {
            'mahalle': ['mahalle', 'mah'],
            'sokak': ['sokak', 'sok'],
            'cadde': ['cadde', 'cad'],
            'bulvar': ['bulvar', 'blv'],
            'apartman': ['apartman', 'apt'],
            'sitesi': ['sitesi', 'site'],
            'blok': ['blok'],
            'kat': ['kat'],
            'daire': ['daire', 'dair'],
            'building_keywords': ['apartman', 'apt', 'sitesi', 'site', 'blok', 'evleri', 'konutları']
        }
        
        # Number extraction patterns
        self.number_patterns = {
            'address_number': re.compile(r'\bno\s*(\d+(?:/\d+)?)\b'),
            'street_number': re.compile(r'\b(\d+)\s+(?:sokak|sok)\b'),
            'building_number': re.compile(r'\b(\d+(?:/\d+)?)\b'),
            'floor_number': re.compile(r'\bkat\s*(\d+)\b'),
            'apartment_number': re.compile(r'\bdaire\s*(\d+)\b')
        }
        
        # Precompile common patterns for performance
        self.postal_code_pattern = re.compile(r'\b\d{5}\b')
        self.phone_pattern = re.compile(r'\b\d{10,11}\b')
        
    def extract_components(self, address):
        """Extract comprehensive address components from normalized Turkish address"""
        if not address or not isinstance(address, str):
            return self._empty_components()
            
        address = address.lower().strip()
        words = address.split()
        
        components = {
            'mahalle': None,
            'sokak': None,
            'cadde': None,
            'bulvar': None,
            'apartman': None,
            'sitesi': None,
            'blok': None,
            'numbers': [],
            'building_numbers': [],
            'floor': None,
            'apartment': None,
            'district': None,
            'city': None,
            'geographic_components': [],
            'building_info': [],
            'postal_code': None,
            'tokens': set(words),
            'length': len(address),
            'word_count': len(words)
        }
        
        # Extract postal codes first to avoid confusion with address numbers
        postal_match = self.postal_code_pattern.search(address)
        if postal_match:
            components['postal_code'] = postal_match.group()
        
        # Process each word with context awareness
        for i, word in enumerate(words):
            word_clean = re.sub(r'[^\w\s]', '', word)
            
            # Extract address components with context
            self._extract_address_component(words, i, word, word_clean, components)
            
            # Extract geographic components
            self._extract_geographic_component(word_clean, components)
            
            # Extract numbers with context
            self._extract_numbers(word, components)
        
        # Extract specific number patterns with regex
        self._extract_pattern_numbers(address, components)
        
        # Post-processing and validation
        self._validate_components(components)
        
        return components
    
    def _empty_components(self):
        """Return empty component structure"""
        return {
            'mahalle': None, 'sokak': None, 'cadde': None, 'bulvar': None,
            'apartman': None, 'sitesi': None, 'blok': None, 'numbers': [],
            'building_numbers': [], 'floor': None, 'apartment': None,
            'district': None, 'city': None, 'geographic_components': [],
            'building_info': [], 'postal_code': None, 'tokens': set(),
            'length': 0, 'word_count': 0
        }
    
    def _extract_address_component(self, words, i, word, word_clean, components):
        """Extract address components with context awareness"""
        # Check for mahalle
        if any(pattern in word for pattern in self.component_patterns['mahalle']):
            if i > 0:
                components['mahalle'] = words[i-1]
            elif i + 1 < len(words):
                components['mahalle'] = words[i+1]
        
        # Check for sokak
        elif any(pattern in word for pattern in self.component_patterns['sokak']):
            if i > 0:
                components['sokak'] = words[i-1]
            elif i + 1 < len(words):
                components['sokak'] = words[i+1]
        
        # Check for cadde
        elif any(pattern in word for pattern in self.component_patterns['cadde']):
            if i > 0:
                components['cadde'] = words[i-1]
            elif i + 1 < len(words):
                components['cadde'] = words[i+1]
        
        # Check for bulvar
        elif any(pattern in word for pattern in self.component_patterns['bulvar']):
            if i > 0:
                components['bulvar'] = words[i-1]
            elif i + 1 < len(words):
                components['bulvar'] = words[i+1]
        
        # Check for building components
        elif any(pattern in word for pattern in self.component_patterns['apartman']):
            if i > 0:
                components['apartman'] = words[i-1]
            components['building_info'].append(word)
        
        elif any(pattern in word for pattern in self.component_patterns['sitesi']):
            if i > 0:
                components['sitesi'] = words[i-1]
            components['building_info'].append(word)
        
        elif any(pattern in word for pattern in self.component_patterns['blok']):
            if i > 0:
                components['blok'] = words[i-1]
            components['building_info'].append(word)
    
    def _extract_geographic_component(self, word_clean, components):
        """Extract geographic components with fuzzy matching"""
        if len(word_clean) < 3:
            return
            
        # Direct match for cities
        if word_clean in self.cities:
            components['city'] = word_clean
            components['geographic_components'].append(('city', word_clean))
        
        # Direct match for districts
        elif word_clean in self.districts:
            components['district'] = word_clean
            components['geographic_components'].append(('district', word_clean))
        
        # Fuzzy matching for cities (only for longer words to avoid false positives)
        elif len(word_clean) > 4:
            city_matches = fuzzy_process.extract(word_clean, list(self.cities), limit=1, scorer=fuzzy_fuzz.ratio)
            if city_matches and city_matches[0][1] > 85:
                components['city'] = word_clean
                components['geographic_components'].append(('city_fuzzy', word_clean))
            
            # Fuzzy matching for districts
            district_matches = fuzzy_process.extract(word_clean, list(self.districts), limit=1, scorer=fuzzy_fuzz.ratio)
            if district_matches and district_matches[0][1] > 85:
                components['district'] = word_clean
                components['geographic_components'].append(('district_fuzzy', word_clean))
    
    def _extract_numbers(self, word, components):
        """Extract numbers from words"""
        if any(char.isdigit() for char in word):
            # Extract numeric parts
            numeric_parts = re.findall(r'\d+', word)
            for num_str in numeric_parts:
                try:
                    num = int(num_str)
                    components['numbers'].append(num)
                    
                    # Categorize numbers based on context and range
                    if 1 <= num <= 999:
                        components['building_numbers'].append(num)
                except ValueError:
                    pass
    
    def _extract_pattern_numbers(self, address, components):
        """Extract numbers using specific patterns"""
        for pattern_name, pattern in self.number_patterns.items():
            matches = pattern.findall(address)
            for match in matches:
                try:
                    if '/' in match:
                        # Handle compound numbers like "10/3"
                        parts = match.split('/')
                        for part in parts:
                            if part.isdigit():
                                num = int(part)
                                if pattern_name == 'floor_number':
                                    components['floor'] = num
                                elif pattern_name == 'apartment_number':
                                    components['apartment'] = num
                                else:
                                    components['numbers'].append(num)
                    else:
                        num = int(match)
                        if pattern_name == 'floor_number':
                            components['floor'] = num
                        elif pattern_name == 'apartment_number':
                            components['apartment'] = num
                        else:
                            components['numbers'].append(num)
                except ValueError:
                    continue
    
    def _validate_components(self, components):
        """Validate and clean extracted components"""
        # Remove duplicates from number lists
        components['numbers'] = list(set(components['numbers']))
        components['building_numbers'] = list(set(components['building_numbers']))
        
        # Sort numbers for consistent comparison
        components['numbers'].sort()
        components['building_numbers'].sort()
        
        # Clean building info
        components['building_info'] = list(set(components['building_info']))

# Build enhanced address clusters
print("\nBuilding enhanced address clusters with parallel processing...")
label_to_addresses = defaultdict(set)
address_to_label = {}

def process_address_batch(batch_data):
    """Process a batch of addresses in parallel"""
    local_label_to_addresses = defaultdict(set)
    local_address_to_label = {}
    
    for addr, label in batch_data:
        normalized_addr = str(addr).strip()
        if normalized_addr and len(normalized_addr) > 3:
            local_label_to_addresses[label].add(normalized_addr)
            local_address_to_label[normalized_addr] = label
    
    return local_label_to_addresses, local_address_to_label

# Split data into batches for parallel processing
batch_size = max(1000, len(train_addr) // N_THREADS)
address_batches = []
for i in range(0, len(train_addr), batch_size):
    batch = list(zip(train_addr.iloc[i:i+batch_size], train_labels.iloc[i:i+batch_size]))
    address_batches.append(batch)

# Process batches in parallel
with ThreadPoolExecutor(max_workers=N_THREADS) as executor:
    futures = [executor.submit(process_address_batch, batch) for batch in address_batches]
    
    for future in tqdm(as_completed(futures), desc="Parallel address processing", total=len(futures)):
        local_label_to_addresses, local_address_to_label = future.result()
        
        for label, addrs in local_label_to_addresses.items():
            label_to_addresses[label].update(addrs)
        address_to_label.update(local_address_to_label)

# Convert sets to lists
for label in label_to_addresses:
    label_to_addresses[label] = list(label_to_addresses[label])

train_addresses = list(address_to_label.keys())
print(f"Unique normalized addresses: {len(train_addresses):,}")
print(f"Unique labels: {len(label_to_addresses):,}")

# Fallback strategy
label_counts = Counter(train_labels)
most_common_labels = label_counts.most_common(3)
fallback_label = most_common_labels[0][0] if most_common_labels else 0
print(f"Fallback label: {fallback_label}")

# Initialize address extractor
extractor = TurkishAddressExtractor(turkish_cities, turkish_districts)

# NOW create the optimized matcher
print("\nCreating optimized Turkish address matcher...")
start_time = time.time()

turkish_matcher = OptimizedTurkishMatcher(
    train_addresses, address_to_label, extractor, fallback_label
)

matcher_creation_time = time.time() - start_time
print(f"Matcher created in {matcher_creation_time:.2f} seconds")

# Enhanced validation phase
print("\nRunning enhanced validation...")
val_sample_size = min(1000, len(val_addr))  # Larger sample for better evaluation
val_indices = np.random.choice(len(val_addr), val_sample_size, replace=False)

val_predictions = []
val_true_labels = []
val_confidences = []
val_match_types = []

correct_count = 0
total_count = 0

for idx in tqdm(val_indices, desc="Enhanced validation"):
    addr = val_addr.iloc[idx]
    true_label = val_labels.iloc[idx]
    
    try:
        pred_label, confidence, match_type = turkish_matcher.match(addr)
        val_predictions.append(pred_label)
        val_true_labels.append(true_label)
        val_confidences.append(confidence)
        val_match_types.append(match_type)
        
        if pred_label == true_label:
            correct_count += 1
        total_count += 1
        
        # Print some examples for debugging
        if total_count % 100 == 0:
            print(f"\nSample {total_count}:")
            print(f"  Address: {addr}")
            print(f"  True: {true_label}, Pred: {pred_label}, Conf: {confidence:.2f}, Type: {match_type}")
            if pred_label != true_label:
                print("  ❌ INCORRECT")
            else:
                print("  ✅ CORRECT")
                
    except Exception as e:
        print(f"Error processing validation sample: {e}")
        val_predictions.append(fallback_label)
        val_true_labels.append(true_label)
        val_confidences.append(0.1)
        val_match_types.append("error")

val_accuracy = correct_count / total_count if total_count > 0 else 0
print(f"\nEnhanced Validation Accuracy: {val_accuracy:.4f} ({val_accuracy*100:.2f}%)")
print(f"Average Validation Confidence: {np.mean(val_confidences):.3f}")

# Analyze validation results in detail
val_match_type_counts = Counter(val_match_types)
print("\nEnhanced Validation Match Types:")
for match_type, count in val_match_type_counts.most_common():
    percentage = count / len(val_match_types) * 100
    print(f"  {match_type}: {count} ({percentage:.1f}%)")

# Calculate accuracy by match type
match_type_accuracy = {}
for match_type in set(val_match_types):
    indices = [i for i, mt in enumerate(val_match_types) if mt == match_type]
    if indices:
        correct = sum(1 for i in indices if val_predictions[i] == val_true_labels[i])
        total = len(indices)
        match_type_accuracy[match_type] = (correct / total, correct, total)

print("\nAccuracy by Match Type:")
for match_type, (acc, correct, total) in match_type_accuracy.items():
    print(f"  {match_type}: {correct}/{total} = {acc:.3f}")

# Process test data
print("\nProcessing test data...")
test_start_time = time.time()

test_addresses = test_data['normalized'].fillna('').astype(str).tolist()

def process_test_batch(batch_addresses):
    """Process a batch of test addresses"""
    batch_results = []
    for addr in batch_addresses:
        try:
            label, confidence, match_type = turkish_matcher.match(addr)
            batch_results.append((label, confidence, match_type))
        except Exception:
            batch_results.append((fallback_label, 0.1, "error"))
    return batch_results

# Process in parallel batches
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

# Confidence distribution
confidence_array = np.array(confidence_scores)
high_conf = np.sum(confidence_array > 0.7)
med_conf = np.sum((confidence_array >= 0.4) & (confidence_array <= 0.7))
low_conf = np.sum(confidence_array < 0.4)

print(f"Confidence Distribution:")
print(f"  High confidence (>0.7): {high_conf:,} ({high_conf/len(confidence_scores)*100:.1f}%)")
print(f"  Medium confidence (0.4-0.7): {med_conf:,} ({med_conf/len(confidence_scores)*100:.1f}%)")
print(f"  Low confidence (<0.4): {low_conf:,} ({low_conf/len(confidence_scores)*100:.1f}%)")
print(f"  Average confidence: {np.mean(confidence_scores):.3f}")

# Match type distribution
match_type_counts = Counter(match_types)
print(f"\nMatch Type Distribution:")
for match_type, count in match_type_counts.most_common():
    percentage = (count / len(match_types)) * 100
    print(f"  {match_type}: {count:,} ({percentage:.1f}%)")

# Fallback analysis
fallback_count = sum(1 for mt in match_types if 'fallback' in mt.lower())
fallback_percentage = (fallback_count / len(match_types)) * 100
print(f"\nFallback Usage: {fallback_count:,} ({fallback_percentage:.1f}%)")

# Save results
print("\nSaving results...")

try:
    # Main results file
    output_data = pd.DataFrame({
        'id': original_test_ids,
        'label': predicted_labels
    })
    output_data.to_csv('labeled_test_optimized.csv', index=False)
    print("✓ Main results saved: labeled_test_optimized.csv")
    
    # Detailed results
    detailed_results = pd.DataFrame({
        'id': original_test_ids,
        'original_address': test_data['address'],
        'normalized_address': test_data['normalized'],
        'predicted_label': predicted_labels,
        'confidence': confidence_scores,
        'match_type': match_types
    })
    detailed_results.to_csv('labeled_test_optimized_detailed.csv', index=False)
    print("✓ Detailed results saved: labeled_test_optimized_detailed.csv")
    
    # Backup
    np.savetxt('predicted_labels_optimized.txt', predicted_labels, fmt='%d')
    print("✓ Backup saved: predicted_labels_optimized.txt")
    
except Exception as e:
    print(f"Error saving files: {e}")

# Performance summary
print("\n" + "="*80)
print("OPTIMIZED TURKISH ADDRESS MATCHING SYSTEM - PERFORMANCE SUMMARY")
print("="*80)

total_time = test_processing_time + matcher_creation_time
print(f"Total Processing Time: {total_time:.2f} seconds")
print(f"  - Matcher Creation: {matcher_creation_time:.2f} seconds")
print(f"  - Test Processing: {test_processing_time:.2f} seconds")
print(f"Processing Speed: {len(test_data)/max(test_processing_time, 0.001):.2f} addresses/second")
print(f"Validation Accuracy: {val_accuracy:.4f} ({val_accuracy*100:.2f}%)")
print(f"Average Confidence: {np.mean(confidence_scores):.3f}")

print(f"\nKey Optimizations Applied:")
print(f"• Enhanced Turkish component extraction for normalized addresses")
print(f"• Multi-level component indexing (mahalle, sokak, cadde, numbers)")
print(f"• Geographic component matching with fuzzy fallback")
print(f"• Ensemble scoring with Turkish-optimized weights")
print(f"• Dynamic confidence thresholding")
print(f"• Parallel processing throughout")
print(f"• Memory-optimized TF-IDF with strategic sampling")
print(f"• Advanced number pattern extraction")
print(f"• Token-based candidate expansion")

memory_usage = psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024
cpu_percent = psutil.cpu_percent()
print(f"\nSystem Resources:")
print(f"  Memory Usage: {memory_usage:.1f} MB")
print(f"  CPU Utilization: {cpu_percent:.1f}%")
print(f"  Threads Used: {N_THREADS}")

print("\nOutput Files Generated:")
print("• labeled_test_optimized.csv - Main submission file")
print("• labeled_test_optimized_detailed.csv - Detailed analysis")
print("• predicted_labels_optimized.txt - Backup predictions")

print("="*80)
print("Turkish Address Matching System - Processing Complete!")
print("="*80)

# Cleanup
print("\nPerforming cleanup...")
gc.collect()
if device == 'cuda':
    torch.cuda.empty_cache()
print("Cleanup completed!")

# Component extraction examples for verification
print("\nComponent Extraction Examples (for verification):")
print("-" * 50)
sample_addresses = test_data['normalized'].dropna().head(3).tolist()
for i, addr in enumerate(sample_addresses, 1):
    components = extractor.extract_components(addr)
    print(f"Example {i}: {addr}")
    print(f"  Mahalle: {components['mahalle']}")
    print(f"  Sokak: {components['sokak']}")
    print(f"  Numbers: {components['numbers'][:5]}")  # Show first 5 numbers
    print(f"  Geographic: {[comp[1] for comp in components['geographic_components']]}")
    print()

print("System ready for production use!")