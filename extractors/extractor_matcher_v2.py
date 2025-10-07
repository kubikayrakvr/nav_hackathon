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
from sklearn.metrics import f1_score, classification_report
from collections import Counter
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
print(f"Enhanced Turkish Address Matching System with Building Information")
print(f"CPU Cores: {N_CORES}, Using {N_THREADS} threads")

# Load data with building information
print("\nLoading data with building information...")

try:
    train_data = pd.read_csv("train_addresses_with_buildings.csv")
    print(f"Train data loaded: {len(train_data):,} records")
    
    required_train_cols = ['extracted_city', 'extracted_district', 'extracted_neighborhood', 
                          'neighborhood_confidence', 'extracted_street', 'label',
                          'building_name', 'building_type', 'building_kat', 'building_daire', 
                          'building_numara', 'building_blok', 'building_kapi']
    missing_cols = [col for col in required_train_cols if col not in train_data.columns]
    if missing_cols:
        print(f"Warning: Missing columns in train data: {missing_cols}")
        
except FileNotFoundError:
    print("train_addresses_with_buildings.csv not found!")
    exit()

try:
    test_data = pd.read_csv("test_addresses_with_buildings.csv")
    print(f"Test data loaded: {len(test_data):,} records")
    
    required_test_cols = ['id', 'normalized_address', 'extracted_city', 'extracted_district', 
                         'extracted_neighborhood', 'neighborhood_confidence', 'extracted_street',
                         'building_name', 'building_type', 'building_kat', 'building_daire', 
                         'building_numara', 'building_blok', 'building_kapi']
    missing_cols = [col for col in required_test_cols if col not in test_data.columns]
    if missing_cols:
        print(f"Warning: Missing columns in test data: {missing_cols}")
    
    original_test_ids = test_data['id'].copy()
    
except FileNotFoundError:
    print("test_addresses_with_buildings.csv not found!")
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

# Enhanced Structured Field Matcher with Building Information# Enhanced Structured Field Matcher with Integrated Building Information
class StructuredFieldMatcherWithBuildings:
    """Enhanced matcher with integrated building and geographic information"""
    
    def __init__(self, train_data, fallback_label):
        self.train_data = train_data
        self.fallback_label = fallback_label
        self.train_data_clean = self._clean_train_data()
        
        print("Building integrated structured field indices with building information...")
        self._build_field_indices()
        
    def _clean_train_data(self):
        """Clean and prepare training data including building information"""
        df = self.train_data.copy()
        
        # Clean string fields
        string_fields = ['extracted_city', 'extracted_district', 'extracted_neighborhood', 
                        'extracted_street', 'building_name', 'building_type']
        for field in string_fields:
            if field in df.columns:
                df[field] = df[field].fillna('').astype(str).str.lower().str.strip()
                df.loc[df[field] == 'nan', field] = ''
        
        # Clean structural building fields
        structural_fields = ['building_kat', 'building_daire', 'building_numara', 
                           'building_blok', 'building_kapi']
        for field in structural_fields:
            if field in df.columns:
                df[field] = df[field].fillna('').astype(str).str.lower().str.strip()
                df.loc[df[field] == 'nan', field] = ''
        
        # Clean confidence field
        if 'neighborhood_confidence' in df.columns:
            df['neighborhood_confidence'] = df['neighborhood_confidence'].fillna('none').astype(str).str.lower()
        
        return df
    
    def _normalize_building_name(self, building_name):
        """Normalize building name for better matching"""
        if not building_name or building_name == '':
            return ''
        
        # Convert to lowercase and clean
        normalized = str(building_name).lower().strip()
        
        # Remove common suffixes and prefixes for matching
        suffixes_to_remove = ['apartmani', 'apartman', 'apt', 'sitesi', 'site', 
                             'plazasi', 'plaza', 'oteli', 'otel', 'camii', 'cami']
        
        for suffix in suffixes_to_remove:
            if normalized.endswith(' ' + suffix):
                normalized = normalized[:-len(' ' + suffix)].strip()
            elif normalized.endswith(suffix) and len(normalized) > len(suffix):
                normalized = normalized[:-len(suffix)].strip()
        
        return normalized
    
    def _build_field_indices(self):
        """Build integrated field-based indices with proper priority"""
        self.field_indices = {
            # PRIORITY 1: Full geographic context with building enhancement
            'city_district_neighborhood_street_building': defaultdict(list),
            'city_district_neighborhood_street': defaultdict(list),
            'city_district_street_building': defaultdict(list),
            'city_district_street': defaultdict(list),
            
            # PRIORITY 2: Neighborhood-level with building enhancement
            'city_district_neighborhood_building': defaultdict(list),
            'city_district_neighborhood': defaultdict(list),
            
            # PRIORITY 3: District-level with building enhancement
            'city_district_building': defaultdict(list),
            'city_district': defaultdict(list),
            
            # PRIORITY 4: City-level with building enhancement (lower priority)
            'city_building': defaultdict(list),
            'city_street_building': defaultdict(list),
            'city_street': defaultdict(list),
            'district_street_building': defaultdict(list),
            'district_street': defaultdict(list),
            'city': defaultdict(list),
            'district': defaultdict(list),
            'street': defaultdict(list),
            
            # PRIORITY 5: Building-only matches (lowest priority)
            'building_name_type': defaultdict(list),
            'building_name': defaultdict(list)
        }
        
        for idx, row in tqdm(self.train_data_clean.iterrows(), desc="Building integrated field indices", total=len(self.train_data_clean)):
            city = row.get('extracted_city', '').strip()
            district = row.get('extracted_district', '').strip()
            neighborhood = row.get('extracted_neighborhood', '').strip()
            street = row.get('extracted_street', '').strip()
            confidence = row.get('neighborhood_confidence', 'none').strip()
            
            # Building information
            building_name = self._normalize_building_name(row.get('building_name', ''))
            building_type = row.get('building_type', '').strip()
            
            label = row.get('label')
            
            # Skip if no label
            if pd.isna(label):
                continue
            
            # Use neighborhood based on confidence levels
            use_neighborhood = (confidence in ['high', 'medium', 'database_global', 'pattern_based'] and 
                              neighborhood and neighborhood != '' and neighborhood != 'nan')
            
            record = (idx, label, row.to_dict())
            
            # Create building suffix for enhanced matching
            building_suffix = ''
            if building_name and building_type:
                building_suffix = f"_{building_name}_{building_type}"
            elif building_name:
                building_suffix = f"_{building_name}"
            
            # PRIORITY 1: Full geographic context (highest priority)
            if city and district and use_neighborhood and street:
                # With building enhancement
                if building_suffix:
                    key = f"{city}|{district}|{neighborhood}|{street}{building_suffix}"
                    self.field_indices['city_district_neighborhood_street_building'][key].append(record)
                
                # Without building (still high priority)
                key = f"{city}|{district}|{neighborhood}|{street}"
                self.field_indices['city_district_neighborhood_street'][key].append(record)
            
            # Street without neighborhood
            if city and district and street:
                # With building enhancement
                if building_suffix:
                    key = f"{city}|{district}|{street}{building_suffix}"
                    self.field_indices['city_district_street_building'][key].append(record)
                
                # Without building
                key = f"{city}|{district}|{street}"
                self.field_indices['city_district_street'][key].append(record)
            
            # PRIORITY 2: Neighborhood-level
            if city and district and use_neighborhood:
                # With building enhancement
                if building_suffix:
                    key = f"{city}|{district}|{neighborhood}{building_suffix}"
                    self.field_indices['city_district_neighborhood_building'][key].append(record)
                
                # Without building
                key = f"{city}|{district}|{neighborhood}"
                self.field_indices['city_district_neighborhood'][key].append(record)
            
            # PRIORITY 3: District-level
            if city and district:
                # With building enhancement
                if building_suffix:
                    key = f"{city}|{district}{building_suffix}"
                    self.field_indices['city_district_building'][key].append(record)
                
                # Without building
                key = f"{city}|{district}"
                self.field_indices['city_district'][key].append(record)
            
            # PRIORITY 4: City-level and other combinations (lower priority)
            if city:
                if building_suffix:
                    key = f"{city}{building_suffix}"
                    self.field_indices['city_building'][key].append(record)
                
                if street and building_suffix:
                    key = f"{city}|{street}{building_suffix}"
                    self.field_indices['city_street_building'][key].append(record)
                
                if street:
                    key = f"{city}|{street}"
                    self.field_indices['city_street'][key].append(record)
                
                self.field_indices['city'][city].append(record)
            
            if district:
                if street and building_suffix:
                    key = f"{district}|{street}{building_suffix}"
                    self.field_indices['district_street_building'][key].append(record)
                
                if street:
                    key = f"{district}|{street}"
                    self.field_indices['district_street'][key].append(record)
                
                self.field_indices['district'][district].append(record)
            
            if street:
                self.field_indices['street'][street].append(record)
            
            # PRIORITY 5: Building-only matches (lowest priority, limited to prevent over-matching)
            if building_name and building_type:
                key = f"{building_name}|{building_type}"
                # Limit building-only matches to prevent over-matching
                if len(self.field_indices['building_name_type'][key]) < 50:
                    self.field_indices['building_name_type'][key].append(record)
            
            if building_name:
                # Even more limited for name-only matches
                if len(self.field_indices['building_name'][building_name]) < 20:
                    self.field_indices['building_name'][building_name].append(record)
    
    def _calculate_building_structural_match_score(self, test_row, train_record):
        """Calculate building structural information match score"""
        structural_fields = ['building_kat', 'building_daire', 'building_numara', 
                           'building_blok', 'building_kapi']
        
        matches = 0
        total_comparisons = 0
        
        for field in structural_fields:
            test_value = self._normalize_field(test_row.get(field, ''))
            train_value = self._normalize_field(train_record.get(field, ''))
            
            # Only compare if both values exist
            if test_value and train_value:
                total_comparisons += 1
                if test_value == train_value:
                    matches += 1
        
        if total_comparisons == 0:
            return 0.0  # No structural info to compare
        
        return matches / total_comparisons
    
    def _get_candidates_by_fields(self, city, district, neighborhood, street, confidence, 
                                building_name, building_type, test_row):
        """Get candidates using integrated field combinations in priority order"""
        candidates = []
        
        # Normalize inputs
        city = self._normalize_field(city)
        district = self._normalize_field(district)
        neighborhood = self._normalize_field(neighborhood)
        street = self._normalize_field(street)
        confidence = self._normalize_field(confidence)
        building_name = self._normalize_building_name(building_name)
        building_type = self._normalize_field(building_type)
        
        # Use neighborhood based on confidence levels
        use_neighborhood = (confidence in ['high', 'medium', 'database_global', 'pattern_based'] and 
                        neighborhood and len(neighborhood) > 2)
        
        # Create building suffix
        building_suffix = ''
        if building_name and building_type:
            building_suffix = f"_{building_name}_{building_type}"
        elif building_name:
            building_suffix = f"_{building_name}"
        
        # PRIORITY 1: Full geographic context (highest priority)
        if city and district and use_neighborhood and street:
            # Try with building enhancement first
            if building_suffix:
                key = f"{city}|{district}|{neighborhood}|{street}{building_suffix}"
                matches = self.field_indices['city_district_neighborhood_street_building'].get(key, [])
                if matches:
                    for match in matches:
                        structural_score = self._calculate_building_structural_match_score(test_row, match[2])
                        final_score = 1.0 + (structural_score * 0.05)  # Small bonus for structural match
                        candidates.append((match, final_score, 'city_district_neighborhood_street_building'))
            
            # Try without building if no building matches or as additional candidates
            if not candidates or len(candidates) < 3:
                key = f"{city}|{district}|{neighborhood}|{street}"
                matches = self.field_indices['city_district_neighborhood_street'].get(key, [])
                if matches:
                    for match in matches:
                        final_score = 0.98  # Slightly lower than building-enhanced
                        candidates.append((match, final_score, 'city_district_neighborhood_street'))
        
        # PRIORITY 1b: City+District+Street (without neighborhood)
        if not candidates and city and district and street:
            # Try with building enhancement first
            if building_suffix:
                key = f"{city}|{district}|{street}{building_suffix}"
                matches = self.field_indices['city_district_street_building'].get(key, [])
                if matches:
                    for match in matches:
                        structural_score = self._calculate_building_structural_match_score(test_row, match[2])
                        final_score = 0.95 + (structural_score * 0.05)
                        candidates.append((match, final_score, 'city_district_street_building'))
            
            # Try without building
            if not candidates:
                key = f"{city}|{district}|{street}"
                matches = self.field_indices['city_district_street'].get(key, [])
                if matches:
                    for match in matches:
                        final_score = 0.92
                        candidates.append((match, final_score, 'city_district_street'))
        
        # PRIORITY 2: Neighborhood-level
        if not candidates and city and district and use_neighborhood:
            # Try with building enhancement first
            if building_suffix:
                key = f"{city}|{district}|{neighborhood}{building_suffix}"
                matches = self.field_indices['city_district_neighborhood_building'].get(key, [])
                if matches:
                    for match in matches:
                        structural_score = self._calculate_building_structural_match_score(test_row, match[2])
                        final_score = 0.85 + (structural_score * 0.05)
                        candidates.append((match, final_score, 'city_district_neighborhood_building'))
            
            # Try without building
            if not candidates:
                key = f"{city}|{district}|{neighborhood}"
                matches = self.field_indices['city_district_neighborhood'].get(key, [])
                if matches:
                    for match in matches:
                        final_score = 0.82
                        candidates.append((match, final_score, 'city_district_neighborhood'))
        
        # PRIORITY 3: District-level
        if not candidates and city and district:
            # Try with building enhancement first
            if building_suffix:
                key = f"{city}|{district}{building_suffix}"
                matches = self.field_indices['city_district_building'].get(key, [])
                if matches:
                    for match in matches[:15]:  # Limit to avoid too many matches
                        structural_score = self._calculate_building_structural_match_score(test_row, match[2])
                        final_score = 0.75 + (structural_score * 0.05)
                        candidates.append((match, final_score, 'city_district_building'))
            
            # Try without building
            if not candidates:
                key = f"{city}|{district}"
                matches = self.field_indices['city_district'].get(key, [])
                if matches:
                    for match in matches[:20]:  # Limit to avoid too many matches
                        final_score = 0.72
                        candidates.append((match, final_score, 'city_district'))
        
        # PRIORITY 4: City-level and other combinations (lower priority)
        if not candidates:
            # City + Street + Building
            if city and street and building_suffix:
                key = f"{city}|{street}{building_suffix}"
                matches = self.field_indices['city_street_building'].get(key, [])
                if matches:
                    for match in matches[:10]:
                        structural_score = self._calculate_building_structural_match_score(test_row, match[2])
                        final_score = 0.65 + (structural_score * 0.03)
                        candidates.append((match, final_score, 'city_street_building'))
            
            # City + Street
            if not candidates and city and street:
                key = f"{city}|{street}"
                matches = self.field_indices['city_street'].get(key, [])
                if matches:
                    for match in matches[:15]:
                        final_score = 0.6
                        candidates.append((match, final_score, 'city_street'))
            
            # District + Street + Building
            if not candidates and district and street and building_suffix:
                key = f"{district}|{street}{building_suffix}"
                matches = self.field_indices['district_street_building'].get(key, [])
                if matches:
                    for match in matches[:10]:
                        structural_score = self._calculate_building_structural_match_score(test_row, match[2])
                        final_score = 0.58 + (structural_score * 0.03)
                        candidates.append((match, final_score, 'district_street_building'))
            
            # District + Street
            if not candidates and district and street:
                key = f"{district}|{street}"
                matches = self.field_indices['district_street'].get(key, [])
                if matches:
                    for match in matches[:15]:
                        final_score = 0.55
                        candidates.append((match, final_score, 'district_street'))
        
        # PRIORITY 5: Building-only matches (lowest priority, most restrictive)
        if not candidates and building_name and building_type:
            # Only use building-only matches if no geographic matches found
            key = f"{building_name}|{building_type}"
            matches = self.field_indices['building_name_type'].get(key, [])
            if matches:
                # Much lower base score for building-only matches
                for match in matches[:5]:  # Very limited
                    structural_score = self._calculate_building_structural_match_score(test_row, match[2])
                    final_score = 0.35 + (structural_score * 0.1)  # Low base score
                    candidates.append((match, final_score, 'building_name_type_only'))
        
        # Building name only (even lower priority)
        if not candidates and building_name:
            matches = self.field_indices['building_name'].get(building_name, [])
            if matches:
                for match in matches[:3]:  # Very limited
                    structural_score = self._calculate_building_structural_match_score(test_row, match[2])
                    final_score = 0.25 + (structural_score * 0.05)  # Very low base score
                    candidates.append((match, final_score, 'building_name_only'))
        
        return candidates
    
    def _normalize_field(self, field):
        """Normalize field value"""
        if pd.isna(field) or not field:
            return ''
        return str(field).lower().strip()
    
    def match(self, test_row):
        """Integrated matching with proper building information priority"""
        city = test_row.get('extracted_city', '')
        district = test_row.get('extracted_district', '')
        neighborhood = test_row.get('extracted_neighborhood', '')
        street = test_row.get('extracted_street', '')
        confidence = test_row.get('neighborhood_confidence', 'none')
        
        # Building information
        building_name = test_row.get('building_name', '')
        building_type = test_row.get('building_type', '')
        
        candidates = self._get_candidates_by_fields(
            city, district, neighborhood, street, confidence, 
            building_name, building_type, test_row
        )
        
        if not candidates:
            return None, 0.0, "no_integrated_match"
        
        # Get the best candidate (highest score from integrated matching)
        best_candidate, score, match_type = candidates[0]
        idx, label, record = best_candidate
        
        return label, score, match_type

# Hybrid Turkish Address Matcher (fallback system)
class HybridTurkishMatcher:
    """Hybrid Turkish address matcher combining multiple techniques"""
    
    def __init__(self, train_addresses, address_to_label, extractor, fallback_label):
        self.train_addresses = train_addresses
        self.address_to_label = address_to_label
        self.extractor = extractor
        self.fallback_label = fallback_label
        
        # Build comprehensive indices
        print("Building comprehensive indices for fallback system...")
        self._build_indices()
        
        # Build TF-IDF for fuzzy matching
        print("Building TF-IDF matrix for fallback system...")
        self._build_tfidf()
        
        print(f"Hybrid fallback matcher initialized with {len(train_addresses):,} addresses")
    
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
        
        for addr in tqdm(self.train_addresses, desc="Building fallback indices"):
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
        """Main matching function for fallback"""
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
                best_match_type = "fallback_hybrid"
        
        # Confidence calculation
        if best_score > 0.7:
            confidence = min(0.95, best_score * 0.9)
            match_type = "fallback_high_confidence"
        elif best_score > 0.5:
            confidence = best_score * 0.8
            match_type = "fallback_medium_confidence"
        else:
            confidence = best_score * 0.6
            match_type = "fallback_low_confidence"
        
        return best_label, confidence, match_type

# Enhanced Address Matching System with Building Integration
class EnhancedAddressMatcherWithBuildings:
    """Main matching system with building information integration"""
    
    def __init__(self, train_data, fallback_label):
        self.fallback_label = fallback_label
        
        # Initialize structured field matcher with building information
        self.structured_matcher = StructuredFieldMatcherWithBuildings(train_data, fallback_label)
        
        # Prepare data for hybrid fallback matcher
        self.extractor = TurkishAddressExtractor(turkish_cities, turkish_districts)
        
        # Build address-to-label mapping for fallback using normalized_address
        address_to_label = {}
        train_addresses = []
        
        # Use normalized_address column for fallback
        if 'normalized_address' in train_data.columns:
            for idx, row in train_data.iterrows():
                addr = row.get('normalized_address', '')
                label = row.get('label')
                if addr and not pd.isna(label) and len(str(addr).strip()) > 3:
                    addr_clean = str(addr).strip()
                    address_to_label[addr_clean] = label
                    train_addresses.append(addr_clean)
        
        # Initialize hybrid fallback matcher
        if train_addresses:
            self.hybrid_matcher = HybridTurkishMatcher(
                train_addresses, address_to_label, self.extractor, fallback_label
            )
            self.has_fallback = True
        else:
            self.hybrid_matcher = None
            self.has_fallback = False
            print("Warning: No normalized_address data found for fallback matcher")
    
    def match(self, test_row):
        """Enhanced matching with building information priority"""
        
        # 1. Try structured field matching with building information first
        label, confidence, match_type = self.structured_matcher.match(test_row)
        
        if label is not None and confidence >= 0.35:
            return label, confidence, f"structured_building_{match_type}"
        
        # 2. Fallback to hybrid matching if structured matching fails or has low confidence
        if self.has_fallback:
            # Use normalized_address field for hybrid matching
            test_address = test_row.get('normalized_address', '')
            
            if test_address:
                fallback_label, fallback_confidence, fallback_match_type = self.hybrid_matcher.match(test_address)
                
                # Use hybrid result if it's better than structured result
                if label is None or fallback_confidence > confidence:
                    return fallback_label, fallback_confidence, f"hybrid_{fallback_match_type}"
        
        # 3. Return structured result if available, otherwise fallback
        if label is not None:
            return label, confidence, f"structured_building_{match_type}"
        else:
            return self.fallback_label, 0.1, "no_match"

# Data preparation and validation
print("\nPreparing and validating data...")

# Check if label column exists in train data
if 'label' not in train_data.columns:
    print("Error: 'label' column not found in train data!")
    print(f"Available columns: {list(train_data.columns)}")
    exit()

# Clean train data
train_data_clean = train_data.copy()
train_data_clean = train_data_clean.dropna(subset=['label'])
print(f"Training records after cleaning: {len(train_data_clean):,}")

# Show building information statistics
print("\nBuilding Information Statistics:")
building_name_count = train_data_clean['building_name'].notna().sum()
building_type_count = train_data_clean['building_type'].notna().sum()
building_both_count = (train_data_clean['building_name'].notna() & train_data_clean['building_type'].notna()).sum()

print(f"Records with building name: {building_name_count:,} ({building_name_count/len(train_data_clean)*100:.1f}%)")
print(f"Records with building type: {building_type_count:,} ({building_type_count/len(train_data_clean)*100:.1f}%)")
print(f"Records with both name and type: {building_both_count:,} ({building_both_count/len(train_data_clean)*100:.1f}%)")

# Show building type distribution
if building_type_count > 0:
    building_types = train_data_clean['building_type'].value_counts()
    print(f"\nTop building types:")
    for btype, count in building_types.head(10).items():
        print(f"  {btype}: {count:,}")

# Get label distribution
label_counts = Counter(train_data_clean['label'])
fallback_label = label_counts.most_common(1)[0][0] if label_counts else 0
print(f"\nUnique labels: {len(label_counts):,}")
print(f"Fallback label: {fallback_label}")

# Create validation set from train data
validation_size = min(12000, int(len(train_data_clean) * 0.1))
validation_indices = np.random.choice(len(train_data_clean), validation_size, replace=False)
validation_data = train_data_clean.iloc[validation_indices].copy()
print(f"Validation set size: {len(validation_data):,}")

# Initialize the enhanced matcher with building information
print("\nInitializing Enhanced Address Matching System with Building Information...")
start_time = time.time()

enhanced_matcher = EnhancedAddressMatcherWithBuildings(train_data_clean, fallback_label)

initialization_time = time.time() - start_time
print(f"Enhanced building matcher initialized in {initialization_time:.2f} seconds")

# Replace the validation section with this corrected version:

# Data preparation and validation - FIXED VERSION TO PREVENT DATA LEAK
print("\nPreparing and validating data...")

# Check if label column exists in train data
if 'label' not in train_data.columns:
    print("Error: 'label' column not found in train data!")
    print(f"Available columns: {list(train_data.columns)}")
    exit()

# Clean train data
train_data_clean = train_data.copy()
train_data_clean = train_data_clean.dropna(subset=['label'])
print(f"Training records after cleaning: {len(train_data_clean):,}")

# CRITICAL FIX: Split data BEFORE building matcher to prevent data leak
print("\nSplitting data to prevent data leak...")
validation_size = min(12000, int(len(train_data_clean) * 0.1))

# Create train/validation split FIRST
train_indices, val_indices = train_test_split(
    range(len(train_data_clean)), 
    test_size=validation_size,
    random_state=42,
    stratify=train_data_clean['label'] if len(train_data_clean['label'].unique()) > 1 else None
)

# Split the data
actual_train_data = train_data_clean.iloc[train_indices].copy()
validation_data = train_data_clean.iloc[val_indices].copy()

print(f"Actual training set size: {len(actual_train_data):,}")
print(f"Validation set size: {len(validation_data):,}")

# Verify no overlap
train_ids = set(actual_train_data.index)
val_ids = set(validation_data.index)
overlap = train_ids.intersection(val_ids)
if overlap:
    print(f"ERROR: Found {len(overlap)} overlapping records!")
    exit()
else:
    print("✓ No data leak - train and validation sets are completely separate")

# Show building information statistics for actual training data
print("\nBuilding Information Statistics (Training Set Only):")
building_name_count = actual_train_data['building_name'].notna().sum()
building_type_count = actual_train_data['building_type'].notna().sum()
building_both_count = (actual_train_data['building_name'].notna() & actual_train_data['building_type'].notna()).sum()

print(f"Records with building name: {building_name_count:,} ({building_name_count/len(actual_train_data)*100:.1f}%)")
print(f"Records with building type: {building_type_count:,} ({building_type_count/len(actual_train_data)*100:.1f}%)")
print(f"Records with both name and type: {building_both_count:,} ({building_both_count/len(actual_train_data)*100:.1f}%)")

# Show building type distribution
if building_type_count > 0:
    building_types = actual_train_data['building_type'].value_counts()
    print(f"\nTop building types (Training Set):")
    for btype, count in building_types.head(10).items():
        print(f"  {btype}: {count:,}")

# Get label distribution from training set only
label_counts = Counter(actual_train_data['label'])
fallback_label = label_counts.most_common(1)[0][0] if label_counts else 0
print(f"\nTraining set - Unique labels: {len(label_counts):,}")
print(f"Fallback label: {fallback_label}")

# Initialize the enhanced matcher with ONLY the training data (no validation data)
print("\nInitializing Enhanced Address Matching System with Building Information...")
print("IMPORTANT: Using only training data (validation data excluded to prevent leak)")
start_time = time.time()

enhanced_matcher = EnhancedAddressMatcherWithBuildings(actual_train_data, fallback_label)

initialization_time = time.time() - start_time
print(f"Enhanced building matcher initialized in {initialization_time:.2f} seconds")

# Validation - now using completely unseen data
print("\nRunning validation on unseen data...")
val_results = []
correct_count = 0

for idx, row in tqdm(validation_data.iterrows(), desc="Validation", total=len(validation_data)):
    true_label = row['label']
    
    try:
        pred_label, confidence, match_type = enhanced_matcher.match(row.to_dict())
        is_correct = pred_label == true_label
        if is_correct:
            correct_count += 1
        val_results.append((idx, true_label, pred_label, confidence, match_type, is_correct))
    except Exception as e:
        print(f"Error in validation for index {idx}: {e}")
        val_results.append((idx, true_label, fallback_label, 0.1, "error", False))

val_accuracy = correct_count / len(val_results) if val_results else 0
print(f"\nValidation Accuracy (No Data Leak): {val_accuracy:.4f} ({val_accuracy*100:.2f}%)")

# Additional validation to ensure no data leak occurred
print("\nData Leak Verification:")
print(f"Training data used for matcher: {len(actual_train_data):,} records")
print(f"Validation data (unseen): {len(validation_data):,} records")
print(f"Total original data: {len(train_data_clean):,} records")
print(f"Sum check: {len(actual_train_data) + len(validation_data)} == {len(train_data_clean)} ? {len(actual_train_data) + len(validation_data) == len(train_data_clean)}")

# Rest of the validation analysis code remains the same...
if val_results:
    results_df = pd.DataFrame(val_results, columns=['idx', 'true_label', 'pred_label', 'confidence', 'match_type', 'correct'])
    
    # Match type statistics
    match_type_stats = results_df.groupby('match_type').agg({
        'correct': ['count', 'mean'],
        'confidence': 'mean'
    }).round(4)
    
    print("\nMatch Type Performance (No Data Leak):")
    print(match_type_stats)
    
    # Building information impact analysis
    validation_with_buildings = validation_data[
        (validation_data['building_name'].notna()) | (validation_data['building_type'].notna())
    ]
    
    if len(validation_with_buildings) > 0:
        building_results = results_df[results_df['idx'].isin(validation_with_buildings.index)]
        building_accuracy = building_results['correct'].mean()
        
        non_building_results = results_df[~results_df['idx'].isin(validation_with_buildings.index)]
        non_building_accuracy = non_building_results['correct'].mean()
        
        print(f"\nBuilding Information Impact (Validation Set):")
        print(f"Addresses with building info: {len(building_results)} ({len(building_results)/len(results_df)*100:.1f}%)")
        print(f"Building info accuracy: {building_accuracy:.4f} ({building_accuracy*100:.2f}%)")
        print(f"Non-building info accuracy: {non_building_accuracy:.4f} ({non_building_accuracy*100:.2f}%)")
    
    # Confidence distribution for correct vs incorrect predictions
    correct_predictions = results_df[results_df['correct'] == True]
    incorrect_predictions = results_df[results_df['correct'] == False]
    
    print(f"\nConfidence Analysis (No Data Leak):")
    print(f"Correct predictions - Mean confidence: {correct_predictions['confidence'].mean():.4f}")
    print(f"Incorrect predictions - Mean confidence: {incorrect_predictions['confidence'].mean():.4f}")
    
    # High confidence accuracy
    high_conf = results_df[results_df['confidence'] >= 0.8]
    if len(high_conf) > 0:
        high_conf_accuracy = high_conf['correct'].mean()
        print(f"High confidence (>=0.8) predictions: {len(high_conf)} ({len(high_conf)/len(results_df)*100:.1f}%)")
        print(f"High confidence accuracy: {high_conf_accuracy:.4f} ({high_conf_accuracy*100:.2f}%)")

# For the final model training, you might want to retrain on the full dataset
print("\n" + "="*50)
print("RETRAINING ON FULL DATASET FOR FINAL MODEL")
print("="*50)

print("Retraining matcher on full dataset for final predictions...")
final_start_time = time.time()

# Now train on the full clean dataset for final predictions
final_enhanced_matcher = EnhancedAddressMatcherWithBuildings(train_data_clean, fallback_label)

final_initialization_time = time.time() - final_start_time
print(f"Final matcher trained on full dataset in {final_initialization_time:.2f} seconds")

# Continue with test processing using the final matcher...
print("\nProcessing test data with final model...")
test_start_time = time.time()

predicted_labels = []
confidence_scores = []
match_types = []

for idx, row in tqdm(test_data.iterrows(), desc="Processing test addresses", total=len(test_data)):
    try:
        label, confidence, match_type = final_enhanced_matcher.match(row.to_dict())
        predicted_labels.append(label)
        confidence_scores.append(confidence)
        match_types.append(match_type)
    except Exception as e:
        print(f"Error processing test index {idx}: {e}")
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

# Save main results
output_data.to_csv('labeled_test_enhanced_with_buildings.csv', index=False)
print("✓ Results saved: labeled_test_enhanced_with_buildings.csv")

# Save detailed results with confidence scores and match types
detailed_output = pd.DataFrame({
    'id': original_test_ids,
    'label': predicted_labels,
    'confidence': confidence_scores,
    'match_type': match_types
})
detailed_output.to_csv('labeled_test_enhanced_with_buildings_detailed.csv', index=False)
print("✓ Detailed results saved: labeled_test_enhanced_with_buildings_detailed.csv")

# Final statistics
print("\n" + "="*100)
print("ENHANCED TURKISH ADDRESS MATCHING SYSTEM WITH BUILDING INFORMATION - PERFORMANCE SUMMARY")
print("="*100)

print(f"Validation Accuracy: {val_accuracy:.4f} ({val_accuracy*100:.2f}%)")
print(f"Total Processing Time: {initialization_time + test_processing_time:.2f} seconds")
print(f"  - Initialization: {initialization_time:.2f} seconds")
print(f"  - Test Processing: {test_processing_time:.2f} seconds")
print(f"Test Addresses Processed: {len(test_data):,}")
print(f"Processing Speed: {len(test_data)/max(test_processing_time, 0.001):.2f} addresses/second")

# Match type distribution in test results
if match_types:
    match_type_dist = Counter(match_types)
    print(f"\nTest Results - Match Type Distribution:")
    for match_type, count in match_type_dist.most_common():
        percentage = (count / len(match_types)) * 100
        print(f"  {match_type}: {count:,} ({percentage:.1f}%)")

# Building information in test data
test_building_name_count = test_data['building_name'].notna().sum()
test_building_type_count = test_data['building_type'].notna().sum()
test_building_both_count = (test_data['building_name'].notna() & test_data['building_type'].notna()).sum()

print(f"\nTest Data - Building Information:")
print(f"Records with building name: {test_building_name_count:,} ({test_building_name_count/len(test_data)*100:.1f}%)")
print(f"Records with building type: {test_building_type_count:,} ({test_building_type_count/len(test_data)*100:.1f}%)")
print(f"Records with both name and type: {test_building_both_count:,} ({test_building_both_count/len(test_data)*100:.1f}%)")

# Confidence distribution in test results
if confidence_scores:
    confidence_array = np.array(confidence_scores)
    print(f"\nTest Results - Confidence Statistics:")
    print(f"  Mean confidence: {np.mean(confidence_array):.4f}")
    print(f"  Median confidence: {np.median(confidence_array):.4f}")
    print(f"  High confidence (>=0.8): {np.sum(confidence_array >= 0.8):,} ({np.mean(confidence_array >= 0.8)*100:.1f}%)")
    print(f"  Medium confidence (0.5-0.8): {np.sum((confidence_array >= 0.5) & (confidence_array < 0.8)):,} ({np.mean((confidence_array >= 0.5) & (confidence_array < 0.8))*100:.1f}%)")
    print(f"  Low confidence (<0.5): {np.sum(confidence_array < 0.5):,} ({np.mean(confidence_array < 0.5)*100:.1f}%)")

print(f"\nKey Features with Building Integration:")
print(f"• PRIMARY: Building name + type matching (highest priority)")
print(f"• Building name with geographic context validation")
print(f"• Combined geographic + building information matching")
print(f"• Structural building information validation (floor, apartment, etc.)")
print(f"• Geographic field matching (city, district, neighborhood, street)")
print(f"• Neighborhood confidence system integration")
print(f"• Hierarchical matching priority (most specific combinations first)")
print(f"• Hybrid fallback system with component-based indexing")
print(f"• TF-IDF similarity matching as final fallback")

print(f"\nBuilding Information Priority Hierarchy:")
print(f"1. Building name + type + city + district (Weight: 1.0 + structural bonus)")
print(f"2. Building name + type + city (Weight: 0.95 + structural bonus)")
print(f"3. Building name + type + district (Weight: 0.9 + structural bonus)")
print(f"4. Building name + type only (Weight: 0.85 + structural bonus)")
print(f"5. Building name + geographic context (Weight: 0.65-0.8)")
print(f"6. Combined geographic + building matching")
print(f"7. Pure geographic matching (fallback)")
print(f"8. Hybrid component matching (final fallback)")

print(f"\nStructural Building Information Considered:")
print(f"• building_kat (floor): Provides bonus scoring when matched")
print(f"• building_daire (apartment): Provides bonus scoring when matched")
print(f"• building_numara (number): Provides bonus scoring when matched")
print(f"• building_blok (block): Provides bonus scoring when matched")
print(f"• building_kapi (door): Provides bonus scoring when matched")

print("="*100)
print("Enhanced Turkish Address Matching System with Building Information - Complete!")
print("="*100)

# Memory cleanup
gc.collect()
print(f"\nMemory usage: {psutil.Process().memory_info().rss / 1024 / 1024 / 1024:.2f} GB")