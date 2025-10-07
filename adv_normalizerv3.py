import pandas as pd
import numpy as np
import re
import gc
from tqdm import tqdm
import warnings
from symspellpy import SymSpell, Verbosity
from collections import Counter, defaultdict
import multiprocessing as mp
from functools import partial
import pickle
import os
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import time
import unicodedata
warnings.filterwarnings('ignore')

print("📦 Enhanced Address Matching System with Geographic Data")

# Memory optimization and performance settings
pd.options.mode.chained_assignment = None
NUM_CORES = mp.cpu_count()
print(f"🔧 Available CPU cores: {NUM_CORES}")

# Load data
print("📊 Loading data...")
dtypes = {'address': 'string', 'label': 'int32'}

try:
    train_data = pd.read_csv("preexisting_data/train.csv", dtype=dtypes)
    print(f"✓ Train data loaded: {len(train_data):,} records")
except FileNotFoundError:
    train_data = pd.read_csv("train.csv", dtype=dtypes)

try:
    test_data = pd.read_csv("preexisting_data/test.csv", dtype={'address': 'string'})
    print(f"✓ Test data loaded: {len(test_data):,} records")
    if 'id' in test_data.columns:
        original_test_ids = test_data['id'].copy()
        print("✓ Original ID column preserved")
    else:
        original_test_ids = pd.Series(range(len(test_data)), name='id')
        print("⚠️ ID column not found, creating sequential IDs")
except FileNotFoundError:
    print("❌ test.csv not found")
    test_data = None

# Load geographic datasets
print("🗺️ Loading geographic datasets...")
geographic_data = {}

try:
    # Load cities
    iller_df = pd.read_csv("address_dataset/iller.csv")
    geographic_data['cities'] = set()
    for city in iller_df['ilAdi']:
        # Normalize Turkish characters to ASCII
        normalized_city = unicodedata.normalize('NFKD', city.upper()).encode('ascii', 'ignore').decode('utf-8')
        geographic_data['cities'].add(normalized_city)
    print(f"✓ Cities loaded: {len(geographic_data['cities'])}")
    
    # Load districts
    ilceler_df = pd.read_csv("address_dataset/ilceler.csv")
    geographic_data['districts'] = set()
    for district in ilceler_df['ilceAdi']:
        normalized_district = unicodedata.normalize('NFKD', district.upper()).encode('ascii', 'ignore').decode('utf-8')
        geographic_data['districts'].add(normalized_district)
    print(f"✓ Districts loaded: {len(geographic_data['districts'])}")
    
    # Load neighborhoods
    mahalleler_df = pd.read_csv("address_dataset/mahalleler.csv")
    geographic_data['neighborhoods'] = set()
    for neighborhood in mahalleler_df['mahalleAdi']:
        normalized_neighborhood = unicodedata.normalize('NFKD', neighborhood.upper()).encode('ascii', 'ignore').decode('utf-8')
        geographic_data['neighborhoods'].add(normalized_neighborhood)
    print(f"✓ Neighborhoods loaded: {len(geographic_data['neighborhoods'])}")
    
    # Load streets for major cities
    city_file_map = {
        'IZMIR': 'İZMİR',
        'MANISA': 'MANİSA', 
        'AYDIN': 'AYDIN',
        'MUGLA': 'MUĞLA',
        'DENIZLI': 'DENİZLİ'
    }
    
    geographic_data['streets'] = set()
    
    for eng_city, tr_city in city_file_map.items():
        try:
            city_streets = pd.read_csv(f"address_dataset/city_sokaklar/{tr_city}.csv")
            street_names = city_streets['Sokak'].dropna()
            for street in street_names:
                normalized_street = unicodedata.normalize('NFKD', street.upper()).encode('ascii', 'ignore').decode('utf-8')
                geographic_data['streets'].add(normalized_street)
            print(f"✓ Streets for {tr_city} loaded: {len(street_names)}")
        except FileNotFoundError:
            print(f"⚠️ Street data for {tr_city} not found")
    
    print(f"✓ Total streets loaded: {len(geographic_data['streets'])}")
    
except FileNotFoundError as e:
    print(f"⚠️ Geographic data not found: {e}")
    geographic_data = {}

class EnhancedTurkishAddressNormalizer:
    """Enhanced normalization with better spelling correction and semantic separation"""
    
    def __init__(self, geographic_data):
        self.geographic_data = geographic_data
        self.setup_patterns()
        self.setup_mappings()
        
    def setup_patterns(self):
        """Initialize regex patterns"""
        # Enhanced patterns for better handling of building numbers and special characters
        self.building_patterns = {
            'building_with_parts': re.compile(
                r'\b(?:no|numara|n)[:\.]?\s*(\d+(?:[/\-]\d+)*[a-zA-Z]*)\s*'
                r'(?:(?:daire|d|apt)[:\.]?\s*(\d+[a-zA-Z]*))?\s*'
                r'(?:(?:kat|k|kata)[:\.]?\s*(\d+))?', 
                re.IGNORECASE
            ),
            'street_number': re.compile(
                r'\b(\d+(?:/\d+)*)\s+(?:sok|sokak|sokağı|sk)\b', 
                re.IGNORECASE
            ),
            'building_code': re.compile(r'\b(\d+)([a-zA-Z]+)\b(?!\s*(?:sok|sk|cad|cd))'),
            'standalone_daire': re.compile(r'\b(?:daire|d)[:\.]?\s*(\d+[a-zA-Z]*)\b', re.IGNORECASE),
            'standalone_kat': re.compile(r'\b(?:kat|k)[:\.]?\s*(\d+)\b', re.IGNORECASE),
            'slash_separated': re.compile(r'(\w+)/(\w+)'),  # For handling slash-separated words
        }
        
        self.geo_patterns = {
            'geo_separator': re.compile(r'(\w+)\s*/\s*(\w+)'),
            'postal_code': re.compile(r'\b(\d{5})\b'),
        }
        
        self.standardization_patterns = {
            'mahalle': re.compile(r'\b(?:mah|mh|mahal|mahallesi|mahalle|mahale|mahalesi)\b\.?', re.IGNORECASE),
            'cadde': re.compile(r'\b(?:cadde|cad|cd|caddesi|cdde|cade|cde)\b', re.IGNORECASE),
            'sokak': re.compile(r'\b(?:sok|sk|sokağı|sokagi|soka|skak)\b', re.IGNORECASE),
            'apartman': re.compile(r'\b(?:apt|ap|apartman|apartmanı|aprt|apart)\b\.?', re.IGNORECASE),
            'bulvar': re.compile(r'\b(?:blv|bulv|bulvar|bulvarı)\b\.?', re.IGNORECASE),
            'merkez': re.compile(r'\b(?:merkez|mrkz|mrk)\b\.?', re.IGNORECASE),
            'koy': re.compile(r'\b(?:köy|koy|köyü|koyu)\b\.?', re.IGNORECASE),
            'blok': re.compile(r'\b(?:blok|block|blk)\b\.?', re.IGNORECASE),
            'sitesi': re.compile(r'\b(?:site|sitesi|sit)\b\.?', re.IGNORECASE),  # Added site pattern
        }
        
        self.cleaning_patterns = {
            'parentheses': re.compile(r'\((.*?)\)'),
            'brackets': re.compile(r'\[(.*?)\]'),
            'whitespace': re.compile(r'\s+'),
            'repeated_words': re.compile(r'\b(\w+)\s+\1\b', re.IGNORECASE),
            'punctuation_clean': re.compile(r'[^\w\s/\-]'),
            'multiple_slashes': re.compile(r'/+'),
            'trailing_punctuation': re.compile(r'[,\.:;]+$'),
            'consecutive_letters': re.compile(r'([a-zA-Z])([a-zA-Z])'),  # For detecting merged words
        }
        
    def setup_mappings(self):
        """Setup character and word mappings"""
        # Turkish to ASCII mapping
        self.turkish_to_ascii = str.maketrans(
            'çğıöşüÇĞİÖŞÜâîûÂÎÛ',
            'cgiosuCGIOSUaiuAIU'
        )
        
        self.standard_replacements = {
            'mahallesi': 'mah', 'sokağı': 'sok', 'caddesi': 'cad',
            'apartmanı': 'apt', 'bulvarı': 'bulvar', 'köyü': 'koy',
            'blok': 'blok', 'block': 'blok', 'sitesi': 'site'
        }
        
        self.stop_words = {
            've', 'ile', 'için', 'kadar', 'gibi', 'olarak', 'üzere', 
            'de', 'da', 'den', 'dan', 'nin', 'nın', 'nun', 'nün', 
            'ki', 'bir', 'bu', 'šu', 'o', 'ise', 'var', 'yok', 'olan'
        }
        
        self.preserve_words = {
            'mah', 'sok', 'cad', 'bulvar', 'apt', 'merkez', 'koy', 'blok',
            'daire', 'kat', 'no', 'sit', 'site', 'sitesi', 'evleri', 'konutları', 'osb',
            'merkezi', 'hastanesi', 'okulu', 'lisesi', 'atölyesi', 'mtal', 
            'meslek', 'teknik', 'anadolu', 'izmir', 'manisa', 'aydin', 'mugla', 'denizli'
        }
        
        # Common Turkish word corrections
        self.common_corrections = {
            'itesi': 'sitesi',
            'sokakno': 'sokak no',
            'caddeno': 'cadde no',
            'aptno': 'apt no',
            'blokno': 'blok no',
            'katno': 'kat no',
            'daireno': 'daire no',
        }
        
        # Add geographic words to preserve
        if self.geographic_data:
            for category in ['cities', 'districts', 'neighborhoods', 'streets']:
                if category in self.geographic_data:
                    for word in self.geographic_data[category]:
                        normalized_word = word.lower().translate(self.turkish_to_ascii)
                        if ' ' in normalized_word:
                            for part in normalized_word.split():
                                if len(part) > 2:
                                    self.preserve_words.add(part)
                        else:
                            if len(normalized_word) > 2:
                                self.preserve_words.add(normalized_word)
    
    def is_geographic_term(self, token):
        """Check if token is a known geographic term"""
        if not self.geographic_data:
            return False
            
        normalized_token = token.upper().translate(self.turkish_to_ascii)
        normalized_token = unicodedata.normalize('NFKD', normalized_token).encode('ascii', 'ignore').decode('utf-8')
        
        for category in ['cities', 'districts', 'neighborhoods', 'streets']:
            if category in self.geographic_data and normalized_token in self.geographic_data[category]:
                return True
                
        return False
    
    def clean_building_numbers(self, text):
        """Clean and standardize building number patterns"""
        def replace_building_parts(match):
            no, daire, kat = match.groups()
            parts = []
            if no:
                parts.append(f"no {no}")
            if daire:
                parts.append(f"daire {daire}")
            if kat:
                parts.append(f"kat {kat}")
            return " ".join(parts) if parts else match.group(0)
        
        text = self.building_patterns['building_with_parts'].sub(replace_building_parts, text)
        text = self.building_patterns['standalone_daire'].sub(r'daire \1', text)
        text = self.building_patterns['standalone_kat'].sub(r'kat \1', text)
        text = self.building_patterns['street_number'].sub(r'\1 sok', text)
        
        def replace_building_code(match):
            num, letter = match.groups()
            return f"{num} {letter.lower()}"
        
        text = self.building_patterns['building_code'].sub(replace_building_code, text)
        
        # Handle slash-separated words (e.g., "a/blok" -> "a blok")
        def replace_slash_separated(match):
            part1, part2 = match.groups()
            return f"{part1} {part2}"
        
        text = self.building_patterns['slash_separated'].sub(replace_slash_separated, text)
        
        # Fix alphanumeric building codes (e.g., "b 2 blok" -> "b2 blok")
        text = re.sub(r'\b([a-zA-Z])\s+(\d+)\s+blok\b', r'\1\2 blok', text)
        
        return text
    
    def clean_geographic_info(self, text):
        """Clean geographic separators and postal codes"""
        def replace_geo_separator(match):
            city, province = match.groups()
            return f"{city.lower()} {province.lower()}"
        
        text = self.geo_patterns['geo_separator'].sub(replace_geo_separator, text)
        text = self.geo_patterns['postal_code'].sub(r' \1 ', text)
        return text
    
    def apply_standardization(self, text):
        """Apply Turkish character normalization and standardizations"""
        text = text.translate(self.turkish_to_ascii)
        text = text.lower()
        
        for pattern_name, pattern in self.standardization_patterns.items():
            replacement = self.standard_replacements.get(pattern_name, pattern_name)
            text = pattern.sub(replacement, text)
        
        return text
    
    def intelligent_token_filtering(self, tokens):
        """Improved token filtering with better semantic preservation"""
        filtered_tokens = []
        
        for i, token in enumerate(tokens):
            if not token.strip():
                continue
            
            # Preserve semantic address components
            if token in self.preserve_words:
                filtered_tokens.append(token)
                continue
                
            # Check if token is a geographic term
            if self.is_geographic_term(token):
                filtered_tokens.append(token)
                continue
                
            # Always preserve numbers and building codes
            if token.isdigit() or re.match(r'^\d+[a-z]*$', token):
                filtered_tokens.append(token)
                continue
            
            # Preserve semantic building patterns
            if re.match(r'^(no|daire|kat|\d+)\s*\w*$', token):
                filtered_tokens.append(token)
                continue
            
            # Preserve geographic patterns
            if '/' in token or len(token) > 8:
                filtered_tokens.append(token)
                continue
            
            # Remove stop words only if not meaningful in context
            if token in self.stop_words:
                if (i < len(tokens) - 1 and 
                    (tokens[i+1] in self.preserve_words or tokens[i+1].isdigit() or self.is_geographic_term(tokens[i+1]))):
                    filtered_tokens.append(token)
                continue
            
            # Keep words of length > 1
            if len(token) > 1 and re.match(r'\w', token):
                filtered_tokens.append(token)
                continue
            
            # Preserve single letters in building context
            if (len(token) == 1 and token.isalpha() and 
                i < len(tokens) - 1 and tokens[i+1] in ['blok']):
                filtered_tokens.append(token)
                continue
        
        return filtered_tokens
    
    def final_cleanup(self, text):
        """Final cleanup with better structure preservation"""
        # Apply common corrections
        for wrong, correct in self.common_corrections.items():
            text = re.sub(r'\b' + wrong + r'\b', correct, text)
        
        text = re.sub(r'no\s*(\d+)', r'no \1', text)
        text = re.sub(r'daire\s*(\d+)', r'daire \1', text)
        text = re.sub(r'kat\s*(\d+)', r'kat \1', text)
        text = re.sub(r'\s+', ' ', text).strip()
        text = self.cleaning_patterns['trailing_punctuation'].sub('', text)
        
        # Fix common merged words
        text = re.sub(r'(\w)([A-Z])', r'\1 \2', text)  # Split camelCase words
        text = re.sub(r'([a-z])([0-9])', r'\1 \2', text)  # Split letters from numbers
        text = re.sub(r'([0-9])([a-z])', r'\1 \2', text)  # Split numbers from letters
        
        # Remove duplicate phrases (e.g., repeated geographic information)
        text = self.remove_duplicate_phrases(text)
        
        return text
    
    def remove_duplicate_phrases(self, text):
        """Remove duplicate phrases that often appear in addresses"""
        # Common patterns of repetition in Turkish addresses
        patterns_to_deduplicate = [
            r'\b(\w+ \w+ \w+)(?:\s+\1)+\b',
            r'\b(\w+ \w+)(?:\s+\1)+\b',
            r'\b(\w+)(?:\s+\1)+\b',
        ]
        
        for pattern in patterns_to_deduplicate:
            text = re.sub(pattern, r'\1', text, flags=re.IGNORECASE)
        
        return text
    
    def normalize_single_address(self, address_text):
        """Main normalization with improved semantic preservation"""
        if pd.isna(address_text) or not str(address_text).strip():
            return ""
        
        text = str(address_text).strip()
        
        # Extract meaningful parentheses content
        parentheses_content = []
        paren_matches = self.cleaning_patterns['parentheses'].findall(text)
        for match in paren_matches:
            if match.strip() and len(match.strip()) > 2:
                clean_match = match.strip().lower().translate(self.turkish_to_ascii)
                if len(clean_match.split()) <= 3:
                    parentheses_content.append(clean_match)
        
        # Remove parentheses and brackets
        text = self.cleaning_patterns['parentheses'].sub(' ', text)
        text = self.cleaning_patterns['brackets'].sub(' ', text)
        
        # Clean building numbers
        text = self.clean_building_numbers(text)
        
        # Clean geographic information
        text = self.clean_geographic_info(text)
        
        # Apply standardization
        text = self.apply_standardization(text)
        
        # Gentle punctuation cleaning
        text = self.cleaning_patterns['punctuation_clean'].sub(' ', text)
        text = self.cleaning_patterns['multiple_slashes'].sub(' ', text)
        
        # Normalize whitespace
        text = self.cleaning_patterns['whitespace'].sub(' ', text).strip()
        
        # Remove repeated words
        text = self.cleaning_patterns['repeated_words'].sub(r'\1', text)
        
        # Token filtering
        tokens = text.split()
        filtered_tokens = self.intelligent_token_filtering(tokens)
        
        # Join tokens and add back meaningful content
        result = ' '.join(filtered_tokens)
        
        # Add back meaningful parentheses content
        if parentheses_content:
            result = result + ' ' + ' '.join(parentheses_content)
        
        # Final cleanup
        result = self.final_cleanup(result)
        
        return result if result else text.strip()

# Enhanced spell checker
class EnhancedTurkishSpellChecker:
    
    def __init__(self, word_frequencies=None, geographic_data=None):
        self.sym_spell = None
        self.cache = {}
        self.geographic_data = geographic_data
        self.setup_symspell(word_frequencies, geographic_data)
    
    def setup_symspell(self, word_frequencies, geographic_data):
        """Setup SymSpell with Turkish dictionary and geographic data"""
        try:
            self.sym_spell = SymSpell(max_dictionary_edit_distance=1, prefix_length=4, count_threshold=3)
            
            # Add word frequencies
            if word_frequencies:
                for word, count in word_frequencies.items():
                    if len(word) > 2 and not word.isdigit() and count >= 3:
                        self.sym_spell.create_dictionary_entry(word, count)
            
            # Add geographic words with high frequency
            if geographic_data:
                for category in ['cities', 'districts', 'neighborhoods', 'streets']:
                    if category in geographic_data:
                        for word in geographic_data[category]:
                            normalized_word = word.lower().translate(str.maketrans(
                                'çğıöşüÇĞİÖŞÜâîûÂÎÛ',
                                'cgiosuCGIOSUaiuAIU'
                            ))
                            if len(normalized_word) > 2:
                                self.sym_spell.create_dictionary_entry(normalized_word, 5000)
                        
        except Exception as e:
            print(f"SymSpell setup failed: {e}")
            self.sym_spell = None
    
    def correct_word(self, word):
        """Conservative spell correction"""
        if not self.sym_spell or len(word) <= 3:
            return word
            
        if word in self.cache:
            return self.cache[word]
        
        # Check if it's a geographic term first
        if self.geographic_data:
            normalized_word = word.upper().translate(str.maketrans(
                'çğıöşüÇĞİÖŞÜâîûÂÎÛ',
                'cgiosuCGIOSUaiuAIU'
            ))
            normalized_word = unicodedata.normalize('NFKD', normalized_word).encode('ascii', 'ignore').decode('utf-8')
            
            for category in ['cities', 'districts', 'neighborhoods', 'streets']:
                if category in self.geographic_data and normalized_word in self.geographic_data[category]:
                    self.cache[word] = word
                    return word
        
        # Only fix obvious errors
        suggestions = self.sym_spell.lookup(word, Verbosity.CLOSEST, max_edit_distance=1)
        
        if suggestions and suggestions[0].distance == 1 and suggestions[0].count > 50:
            result = suggestions[0].term
        else:
            result = word
        
        self.cache[word] = result
        return result

# Integration
class EnhancedBatchProcessor:
    
    def __init__(self, normalizer, spell_checker=None):
        self.normalizer = normalizer
        self.spell_checker = spell_checker
        self.common_typos = {
            'itesi': 'sitesi',
            'sokakno': 'sokak no',
            'caddeno': 'cadde no',
            'aptno': 'apt no',
            'blokno': 'blok no',
            'katno': 'kat no',
            'daireno': 'daire no',
        }
        
    def process_batch(self, address_batch, use_spell_check=True):  # Default: Enable spell check
        """Process batch with spell checking"""
        results = []
        
        for addr in address_batch:
            # Apply normalization
            normalized = self.normalizer.normalize_single_address(addr)
            
            # Apply spell checking
            if use_spell_check and self.spell_checker and normalized:
                normalized = self.apply_conservative_spell_correction(normalized)
            
            results.append(normalized)
        
        return results
    
    def apply_conservative_spell_correction(self, text):
        """Conservative spell correction with common typo fixes"""
        if not text:
            return text
            
        tokens = text.split()
        corrected_tokens = []
        
        protected_patterns = [
            re.compile(r'^no\s*\w+$'),
            re.compile(r'^daire\s*\d+$'),
            re.compile(r'^kat\s*\d+$'),
            re.compile(r'^\d+\s*sok$'),
            re.compile(r'^\w+\s+\w+$'),
            re.compile(r'^\d+[a-z]*$'),
        ]
        
        protected_words = {
            'mah', 'sok', 'cad', 'bulvar', 'apt', 'merkez', 'koy', 'blok',
            'daire', 'kat', 'no', 'sit', 'site', 'sitesi', 'evleri', 'konutları', 'osb'
        }
        
        for token in tokens:
            should_protect = (
                any(pattern.match(token) for pattern in protected_patterns) or
                token in protected_words or
                token.isdigit() or
                len(token) <= 3 or
                token.isupper()
            )
            
            if should_protect:
                corrected_tokens.append(token)
            else:
                corrected = self.spell_checker.correct_word(token) if self.spell_checker else token
                corrected_tokens.append(corrected)
        
        corrected_text = ' '.join(corrected_tokens)
        
        # Apply common typo corrections
        for typo, correction in self.common_typos.items():
            corrected_text = corrected_text.replace(typo, correction)
        
        return corrected_text

# Main execution
print("🚀 Initializing ENHANCED normalization system with geographic data...")

# Create the enhanced normalizer
enhanced_normalizer = EnhancedTurkishAddressNormalizer(geographic_data)

# Enhanced batch processing
def normalize_batch_enhanced(addresses_batch, use_spell_check=True, spell_checker=None):
    """Enhanced batch normalization with geographic data"""
    processor = EnhancedBatchProcessor(enhanced_normalizer, spell_checker)
    return processor.process_batch(addresses_batch, use_spell_check)

print("✅ Enhanced normalization system ready!")

# Build spell checking dictionary
print("📚 Building spell checking dictionary...")

# Word frequency counting
print("📊 Calculating word frequencies...")
BATCH_SIZE = 5000

def count_words_enhanced(address_batch):
    """Word counting with enhanced normalization"""
    word_counts = Counter()
    normalized_batch = normalize_batch_enhanced(address_batch, use_spell_check=False)
    
    for addr in normalized_batch:
        if addr and len(addr.strip()) > 0:
            word_counts.update(addr.split())
    
    return word_counts

# Process in batches
train_word_counts = Counter()
total_addresses = len(train_data)
address_batches = [train_data["address"].iloc[i:i+BATCH_SIZE].tolist() 
                  for i in range(0, total_addresses, BATCH_SIZE)]

print(f"🚀 Processing {len(address_batches)} batches for word counting...")

if NUM_CORES > 1:
    with ProcessPoolExecutor(max_workers=min(NUM_CORES//2, 4)) as executor:
        batch_counters = list(tqdm(
            executor.map(count_words_enhanced, address_batches),
            total=len(address_batches),
            desc="Word counting"
        ))
    
    for counter in batch_counters:
        train_word_counts.update(counter)
else:
    for batch in tqdm(address_batches, desc="Word counting"):
        batch_counter = count_words_enhanced(batch)
        train_word_counts.update(batch_counter)

print(f"📈 Unique words collected: {len(train_word_counts)}")
print(f"📈 Most common words: {train_word_counts.most_common(10)}")

# Create enhanced spell checker
spell_checker = EnhancedTurkishSpellChecker(train_word_counts, geographic_data)

# Process train data
print("🔄 Processing train data with enhanced normalization...")
train_batches = [train_data["address"].iloc[i:i+BATCH_SIZE].tolist() 
                for i in range(0, len(train_data), BATCH_SIZE)]

print(f"🚀 Training data normalization ({len(train_batches)} batches)...")

if NUM_CORES > 1:
    with ProcessPoolExecutor(max_workers=min(NUM_CORES//2, 6)) as executor:
        normalized_batches = list(tqdm(
            executor.map(partial(normalize_batch_enhanced, use_spell_check=True, spell_checker=spell_checker), train_batches),
            total=len(train_batches),
            desc="Train normalization"
        ))
    
    train_normalized = []
    for batch_result in normalized_batches:
        train_normalized.extend(batch_result)
else:
    train_normalized = []
    for batch in tqdm(train_batches, desc="Train normalization"):
        batch_result = normalize_batch_enhanced(batch, use_spell_check=True, spell_checker=spell_checker)
        train_normalized.extend(batch_result)

train_data['normalized'] = train_normalized

# Process test data
if test_data is not None:
    test_batches = [test_data["address"].iloc[i:i+BATCH_SIZE].tolist() 
                   for i in range(0, len(test_data), BATCH_SIZE)]
    
    print(f"🚀 Test data normalization ({len(test_batches)} batches)...")
    
    if NUM_CORES > 1:
        with ProcessPoolExecutor(max_workers=min(NUM_CORES//2, 6)) as executor:
            test_normalized_batches = list(tqdm(
                executor.map(partial(normalize_batch_enhanced, use_spell_check=True, spell_checker=spell_checker), test_batches),
                total=len(test_batches),
                desc="Test normalization"
            ))
        
        test_normalized = []
        for batch_result in test_normalized_batches:
            test_normalized.extend(batch_result)
    else:
        test_normalized = []
        for batch in tqdm(test_batches, desc="Test normalization"):
            batch_result = normalize_batch_enhanced(batch, use_spell_check=True, spell_checker=spell_checker)
            test_normalized.extend(batch_result)
    
    test_data['normalized'] = test_normalized

# Save results
print("💾 Saving enhanced normalized data...")

train_output = pd.DataFrame({
    'address': train_data['address'],
    'normalized': train_data['normalized'],
    'label': train_data['label']
})
train_output.to_csv('train_normalized.csv', index=False)
print("✓ Enhanced train data saved: train_normalized.csv")

if test_data is not None:
    test_output = pd.DataFrame({
        'id': original_test_ids,
        'address': test_data['address'],
        'normalized': test_data['normalized']
    })
    test_output.to_csv('test_normalized.csv', index=False)
    print("✓ Enhanced test data saved: test_normalized.csv")

# Show comparison examples
print("\n📊 ENHANCED vs ORIGINAL COMPARISON:")
print("=" * 120)
print("Key Enhancements:")
print("- Improved handling of '/' characters")
print("- Better separation of merged words")
print("- Enhanced spelling correction with common Turkish typos")
print("- Better preservation of geographic information")
print("- Improved handling of building numbers and codes")
print("=" * 120)

for i in range(min(5, len(train_data))):
    original = train_data.iloc[i]['address']
    normalized = train_data.iloc[i]['normalized']
    print(f"Original:   {original}")
    print(f"Enhanced:   {normalized}")
    print("-" * 80)

print("\n🎉 ENHANCED NORMALIZATION COMPLETE")
print("=" * 80)
print("Generated Files:")
print("• train_normalized.csv - Training data with enhanced normalization")
print("• test_normalized.csv - Test data with enhanced normalization")
print("=" * 80)

gc.collect()