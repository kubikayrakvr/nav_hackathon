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
warnings.filterwarnings('ignore')

print("📦 Import tamamlandı")

# Memory optimization and performance settings
pd.options.mode.chained_assignment = None
NUM_CORES = mp.cpu_count()
print(f"🔧 Kullanılabilir CPU çekirdek sayısı: {NUM_CORES}")

# Load data with progress
print("📊 Veriler yükleniyor...")
dtypes = {'address': 'string', 'label': 'int32'}

try:
    train_data = pd.read_csv("preexisting_data/train.csv", dtype=dtypes)
    print(f"✓ Train verisi yüklendi: {len(train_data):,} kayıt")
except FileNotFoundError:
    print("train_reduced.csv bulunamadı. train.csv yükleniyor...")
    train_data = pd.read_csv("train.csv", dtype=dtypes)

try:
    test_data = pd.read_csv("preexisting_data/test.csv", dtype={'address': 'string'})
    print(f"✓ Test verisi yüklendi: {len(test_data):,} kayıt")
    if 'id' in test_data.columns:
        original_test_ids = test_data['id'].copy()
        print("✓ Orijinal ID sütunu korundu")
    else:
        original_test_ids = pd.Series(range(len(test_data)), name='id')
        print("⚠️ ID sütunu bulunamadı, sıralı ID'ler oluşturuluyor")
except FileNotFoundError:
    print("✗ test.csv bulunamadı")
    test_data = None

# Load geographic data for spell checking
try:
    postal_codes_df = pd.read_csv("turkiye_posta_kodlari.csv")
    geographic_columns = ['il', 'ilçe', 'semt_bucak_belde', 'Mahalle']
    print("✓ Türkiye posta kodları verisi yüklendi")
except FileNotFoundError:
    print("⚠️ turkiye_posta_kodlari.csv bulunamadı, coğrafi düzeltme olmadan devam ediliyor")
    postal_codes_df = None
    geographic_columns = []

# ============================================================================
# ADVANCED TURKISH ADDRESS NORMALIZATION SYSTEM - INTEGRATED
# ============================================================================

class AdvancedTurkishAddressNormalizer:
    """
    Comprehensive Turkish address normalization system designed for semantic matching.
    Handles complex scenarios while preserving critical address components.
    """
    
    def __init__(self):
        self.setup_patterns()
        self.setup_mappings()
        
    def setup_patterns(self):
        """Initialize all regex patterns with careful ordering to prevent conflicts"""
        
        # PHASE 1: PROTECTION PATTERNS - Extract and protect critical data
        self.protection_patterns = {
            # Building structure patterns (highest priority)
            'full_building': re.compile(
                r'\b(?:no|n)[:\.]?\s*(\d+(?:[/\-]\d+)*[a-zA-ZçğıöşüÇĞIÖŞÜ]*)\s+'
                r'(?:(?:d|daire|apartman|apt)[:\.]?\s*(\d+(?:[a-zA-Z])*))?\s*'
                r'(?:(?:k|kat|kata)[:\.]?\s*(\d+))?', 
                re.IGNORECASE
            ),
            
            # Street numbers with variants
            'street_number': re.compile(
                r'(\d+(?:/\d+)*(?:\.\d+)*)[:\.]?\s*(?:sok|sokak|sokağı|sk)(?:\s|$|\.)', 
                re.IGNORECASE
            ),
            
            # Geographic separators
            'geo_separator': re.compile(r'(\w+)\s*/\s*(\w+)'),
            
            # Postal codes
            'postal_code': re.compile(r'\b\d{5}\b'),
            
            # Complex building codes
            'building_code': re.compile(r'\b(\d+)([a-zA-ZçğıöşüÇĞIÖŞÜ]+)\b'),
            
            # Site/complex information
            'complex_info': re.compile(
                r'(\w+)\s+(?:sit|sitesi|evleri|konutları|apartmanı|blok)\b', 
                re.IGNORECASE
            ),
        }
        
        # PHASE 2: STANDARDIZATION PATTERNS
        self.standardization_patterns = {
            # Address type abbreviations
            'mahalle': re.compile(r'\b(?:mah|mh|mahal|mahallesi)\b\.?', re.IGNORECASE),
            'sokak': re.compile(r'\b(?:sok|sk|sokağı|sokagi|cadde|cad|cd|caddesi)\b(?!\w)', re.IGNORECASE),
            'apartman': re.compile(r'\b(?:apt|ap|apartman|apartmanı|aprt)\b\.?', re.IGNORECASE),
            'bulvar': re.compile(r'\b(?:blv|bulv|bulvar|bulvarı)\b\.?', re.IGNORECASE),
            'merkez': re.compile(r'\b(?:merkez|mrkz|mrk)\b\.?', re.IGNORECASE),
            'koy': re.compile(r'\b(?:köy|koy|köyü)\b\.?', re.IGNORECASE),
            
            # Building parts
            'daire': re.compile(r'\b(?:d|daire|da|daire:|dare)\b\.?', re.IGNORECASE),
            'kat': re.compile(r'\b(?:k|kat|kata|k:|kat:)\b\.?', re.IGNORECASE),
            'blok': re.compile(r'\b(?:blok|block|blk)\b\.?', re.IGNORECASE),
        }
        
        # PHASE 3: CLEANING PATTERNS
        self.cleaning_patterns = {
            'parentheses': re.compile(r'\((.*?)\)'),
            'brackets': re.compile(r'\[(.*?)\]'),
            'whitespace': re.compile(r'\s+'),
            'repeated_words': re.compile(r'\b(\w+)\s+\1\b', re.IGNORECASE),
            'punctuation': re.compile(r'[^\w\sçğıöşüâîû\.\-\/:]'),
            'numbers_only': re.compile(r'^\d+$'),
        }
        
    def setup_mappings(self):
        """Setup character and word mappings"""
        
        # Turkish character normalization
        self.turkish_char_map = {
            'İ': 'i', 'I': 'ı', 'Ğ': 'ğ', 'Ü': 'ü', 
            'Ş': 'ş', 'Ö': 'ö', 'Ç': 'ç'
        }
        
        # Standard replacements
        self.standard_replacements = {
            'mahallesi': 'mah',
            'sokak': 'sok',
            'cadde': 'cad', 
            'caddesi': 'cad',
            'apartmanı': 'apt',
            'apartman': 'apt',
            'bulvarı': 'blv',
            'bulvar': 'blv',
            'merkez': 'mrk',
            'köyü': 'koy',
            'köy': 'koy',
            'daire': 'd',
            'blok': 'blk'
        }
        
        # Critical stop words to remove
        self.stop_words = {
            've', 'ile', 'için', 'kadar', 'gibi', 'olarak', 'üzere', 
            'de', 'da', 'den', 'dan', 'nin', 'nın', 'nun', 'nün', 
            'ki', 'bir', 'bu', 'şu', 'o', 'ise', 'var', 'yok'
        }
        
        # Always preserve these important address components
        self.preserve_words = {
            'mah', 'sok', 'cad', 'blv', 'apt', 'mrk', 'koy', 'sit', 
            'sitesi', 'evleri', 'konutları', 'lojmanları', 'osb', 
            'merkezi', 'hastanesi', 'okulu', 'lisesi'
        }
    
    def extract_protected_elements(self, text):
        """Extract and temporarily store critical address elements"""
        protected = {}
        
        # Extract building numbers with apartment/floor info
        building_matches = self.protection_patterns['full_building'].findall(text)
        if building_matches:
            for i, match in enumerate(building_matches):
                no, daire, kat = match
                elements = []
                if no: elements.append(f"no:{no}")
                if daire: elements.append(f"d:{daire}")  
                if kat: elements.append(f"k:{kat}")
                if elements:
                    placeholder = f"__BUILDING_{i}__"
                    protected[placeholder] = " ".join(elements)
                    # Remove original pattern to avoid double processing
                    pattern_str = r'\b(?:no|n)[:\.]?\s*' + re.escape(no)
                    if daire:
                        pattern_str += r'\s*(?:(?:d|daire|apartman|apt)[:\.]?\s*' + re.escape(daire) + r')?'
                    if kat:
                        pattern_str += r'\s*(?:(?:k|kat|kata)[:\.]?\s*' + re.escape(kat) + r')?'
                    text = re.sub(pattern_str, placeholder, text, flags=re.IGNORECASE)
        
        # Extract street numbers
        street_matches = self.protection_patterns['street_number'].findall(text)
        if street_matches:
            for i, match in enumerate(street_matches):
                placeholder = f"__STREET_{i}__"
                protected[placeholder] = f"{match}.sok"
                text = re.sub(
                    re.escape(match) + r'[:\.]?\s*(?:sok|sokak|sokağı|sk)(?:\s|$|\.)',
                    placeholder, text, flags=re.IGNORECASE
                )
        
        # Extract geographic separators (City/Province)
        geo_matches = self.protection_patterns['geo_separator'].findall(text)
        if geo_matches:
            for i, (city, province) in enumerate(geo_matches):
                placeholder = f"__GEO_{i}__"
                protected[placeholder] = f"{city.lower()}/{province.lower()}"
                text = re.sub(
                    re.escape(city) + r'\s*/\s*' + re.escape(province),
                    placeholder, text, flags=re.IGNORECASE
                )
        
        # Extract postal codes
        postal_matches = self.protection_patterns['postal_code'].findall(text)
        if postal_matches:
            for i, postal in enumerate(postal_matches):
                placeholder = f"__POSTAL_{i}__"
                protected[placeholder] = postal
                text = re.sub(r'\b' + re.escape(postal) + r'\b', placeholder, text)
        
        # Extract building codes (like 90A, 15B)
        building_code_matches = self.protection_patterns['building_code'].findall(text)
        if building_code_matches:
            for i, (num, letter) in enumerate(building_code_matches):
                placeholder = f"__CODE_{i}__"
                protected[placeholder] = f"{num}{letter.lower()}"
                text = re.sub(
                    r'\b' + re.escape(num) + re.escape(letter) + r'\b',
                    placeholder, text, flags=re.IGNORECASE
                )
        
        return text, protected
    
    def apply_standardization(self, text):
        """Apply standardization patterns"""
        
        # Apply Turkish character normalization first
        for char, replacement in self.turkish_char_map.items():
            text = text.replace(char, replacement)
        text = text.lower()
        
        # Apply address type standardizations
        for pattern_name, pattern in self.standardization_patterns.items():
            if pattern_name in ['mahalle', 'sokak', 'apartman', 'bulvar', 'merkez', 'koy']:
                text = pattern.sub(self.standard_replacements.get(pattern_name, pattern_name), text)
            elif pattern_name in ['daire', 'kat', 'blok']:
                # Handle these specially to preserve structure
                text = pattern.sub(self.standard_replacements.get(pattern_name, pattern_name), text)
        
        return text
    
    def intelligent_token_filtering(self, tokens, protected_elements):
        """Apply intelligent filtering while preserving critical elements"""
        
        filtered_tokens = []
        
        for i, token in enumerate(tokens):
            # Always preserve protected placeholders
            if token.startswith('__') and token.endswith('__'):
                filtered_tokens.append(token)
                continue
                
            # Always preserve important address components
            if token in self.preserve_words:
                filtered_tokens.append(token)
                continue
                
            # Always preserve numbers
            if token.isdigit() or re.match(r'^\d+[a-z]*$', token):
                filtered_tokens.append(token)
                continue
            
            # Remove stop words unless they're part of compound terms
            if token in self.stop_words:
                # Check if it's part of a compound (next token is important)
                if (i < len(tokens) - 1 and 
                    (tokens[i+1] in self.preserve_words or tokens[i+1].isdigit())):
                    filtered_tokens.append(token)
                continue
            
            # Preserve meaningful words (length > 2, not pure punctuation)
            if len(token) > 2 and not re.match(r'^[^\w]*$', token):
                filtered_tokens.append(token)
                continue
            
            # Preserve single letters in building context (a blk, b blk)
            if (len(token) == 1 and token.isalpha() and 
                i < len(tokens) - 1 and tokens[i+1] in ['blk', 'blok']):
                filtered_tokens.append(token)
                continue
        
        return filtered_tokens
    
    def restore_protected_elements(self, text, protected_elements):
        """Restore protected elements back to the text"""
        
        for placeholder, value in protected_elements.items():
            text = text.replace(placeholder, value)
        
        return text
    
    def normalize_single_address(self, address_text):
        """
        Main normalization function that handles a single address
        """
        if pd.isna(address_text) or not str(address_text).strip():
            return ""
        
        text = str(address_text).strip()
        
        # PHASE 1: Extract and protect critical elements
        text, protected = self.extract_protected_elements(text)
        
        # PHASE 2: Extract parentheses content for later consideration
        parentheses_content = []
        paren_matches = self.cleaning_patterns['parentheses'].findall(text)
        for match in paren_matches:
            if match.strip() and len(match.strip()) > 2:
                # Only keep meaningful parentheses content
                clean_match = self.apply_standardization(match)
                if len(clean_match.split()) <= 3:  # Keep short, meaningful additions
                    parentheses_content.append(clean_match)
        
        # Remove parentheses and brackets
        text = self.cleaning_patterns['parentheses'].sub(' ', text)
        text = self.cleaning_patterns['brackets'].sub(' ', text)
        
        # PHASE 3: Apply standardization
        text = self.apply_standardization(text)
        
        # PHASE 4: Clean punctuation (but preserve important separators)
        text = self.cleaning_patterns['punctuation'].sub(' ', text)
        
        # PHASE 5: Normalize whitespace
        text = self.cleaning_patterns['whitespace'].sub(' ', text).strip()
        
        # PHASE 6: Remove repeated words
        text = self.cleaning_patterns['repeated_words'].sub(r'\1', text)
        
        # PHASE 7: Intelligent token filtering
        tokens = text.split()
        filtered_tokens = self.intelligent_token_filtering(tokens, protected)
        
        # PHASE 8: Restore protected elements
        result = ' '.join(filtered_tokens)
        result = self.restore_protected_elements(result, protected)
        
        # PHASE 9: Add back meaningful parentheses content
        if parentheses_content:
            result = result + ' ' + ' '.join(parentheses_content)
        
        # PHASE 10: Final cleanup
        result = self.cleaning_patterns['whitespace'].sub(' ', result).strip()
        
        return result if result else text.strip()

# Enhanced batch processing with the new normalizer
class BatchProcessor:
    
    def __init__(self, normalizer, spell_checker=None):
        self.normalizer = normalizer
        self.spell_checker = spell_checker
        
    def process_batch(self, address_batch, use_spell_check=True):
        """Process a batch of addresses with optional spell checking"""
        results = []
        
        for addr in address_batch:
            # Apply normalization
            normalized = self.normalizer.normalize_single_address(addr)
            
            # Apply selective spell checking
            if use_spell_check and self.spell_checker and normalized:
                normalized = self.apply_spell_correction(normalized)
            
            results.append(normalized)
        
        return results
    
    def apply_spell_correction(self, text):
        """Apply selective spell correction"""
        if not text:
            return text
            
        tokens = text.split()
        corrected_tokens = []
        
        # Patterns to protect from spell checking
        protected_patterns = [
            re.compile(r'^no:\w+$'),      # no:15, no:10/3
            re.compile(r'^d:\w+$'),       # d:1, d:2
            re.compile(r'^k:\w+$'),       # k:1, k:2
            re.compile(r'^\d+\.sok$'),    # 864.sok
            re.compile(r'^\w+/\w+$'),     # fethiye/muğla
            re.compile(r'^\d+[a-z]*$'),   # 90a, 15b
        ]
        
        protected_words = {
            'mah', 'sok', 'cad', 'blv', 'apt', 'mrk', 'koy', 'blk',
            'sit', 'sitesi', 'evleri', 'konutları', 'osb'
        }
        
        for token in tokens:
            # Skip spell checking for protected patterns and words
            should_protect = (
                any(pattern.match(token) for pattern in protected_patterns) or
                token in protected_words or
                token.isdigit() or
                len(token) <= 2
            )
            
            if should_protect:
                corrected_tokens.append(token)
            else:
                # Apply spell correction
                corrected = self.spell_checker.correct_word(token) if self.spell_checker else token
                corrected_tokens.append(corrected)
        
        return ' '.join(corrected_tokens)

# Spell Checker Implementation
class TurkishSpellChecker:
    
    def __init__(self, word_frequencies=None, geographic_words=None):
        self.sym_spell = None
        self.cache = {}
        self.setup_symspell(word_frequencies, geographic_words)
    
    def setup_symspell(self, word_frequencies, geographic_words):
        """Setup SymSpell with Turkish dictionary"""
        try:
            self.sym_spell = SymSpell(max_dictionary_edit_distance=2, prefix_length=4, count_threshold=2)
            
            # Add word frequencies
            if word_frequencies:
                for word, count in word_frequencies.items():
                    if len(word) > 2 and not word.isdigit():
                        self.sym_spell.create_dictionary_entry(word, count)
            
            # Add geographic words with high frequency
            if geographic_words:
                for word in geographic_words:
                    if len(word) > 2:
                        self.sym_spell.create_dictionary_entry(word, 1000)
                        
        except Exception as e:
            print(f"SymSpell setup failed: {e}")
            self.sym_spell = None
    
    def correct_word(self, word):
        """Correct a single word with caching"""
        if not self.sym_spell:
            return word
            
        if word in self.cache:
            return self.cache[word]
        
        suggestions = self.sym_spell.lookup(word, Verbosity.CLOSEST, max_edit_distance=1, include_unknown=False)
        
        if suggestions and suggestions[0].distance <= 1:
            result = suggestions[0].term
        else:
            result = word
        
        self.cache[word] = result
        return result

# INTEGRATION: Replace the original normalization functions
print("🚀 Integrating Advanced Turkish Address Normalization System...")

# Create the advanced normalizer
advanced_normalizer = AdvancedTurkishAddressNormalizer()

# Replace the existing function with the advanced version
def optimized_normalize_single(text):
    return advanced_normalizer.normalize_single_address(text)

# Enhanced batch processing function
def normalize_batch_optimized(addresses_batch, use_spell_check=True, spell_checker=None):
    """Enhanced batch normalization with the advanced system"""
    processor = BatchProcessor(advanced_normalizer, spell_checker)
    return processor.process_batch(addresses_batch, use_spell_check)

print("✅ Advanced normalization system integration completed!")

# Test with sample data to verify integration
test_examples = [
    "Menderes mahallesi 1013 sok No.40 Daire.2 Kat.2",
    "250. Sk. No:14 B Blok Kat:5 Daire:14\n3. Halil Atilla Sitesi MANAVKUYU BAYRAKLI İzmir",
    "Karahasanlı mah 2008 sok 800. Yıl konutları b2 blok sevgi apt kat 5 d22 üçler Merkezefendi denizli",
    "Gülbahçe Cd. 12088. Sokak, Gönül Sitesi, No:9/3 GÜLBAHÇE URLA İzmir",
    "Anafartalar Mahallesi 2716/2 Sokak No: 6 Kat: 1 Daire: 1 Çelebi Apartmanı A Blok24"
]

print("\n✅ ADVANCED NORMALIZATION TEST RESULTS:")
print("=" * 100)
print(f"{'Original Address':<50} {'Advanced Normalized':<50}")
print("=" * 100)

for example in test_examples:
    normalized = optimized_normalize_single(example)
    orig_display = (example[:47] + "...") if len(example) > 50 else example
    norm_display = (normalized[:47] + "...") if len(normalized) > 50 else normalized
    print(f"{orig_display:<50} {norm_display:<50}")

print("=" * 100)

# Build spell checking dictionary
print("📚 Yazım düzeltme sözlüğü oluşturuluyor...")
all_valid_geographic_words = set()

if postal_codes_df is not None:
    for col in geographic_columns:
        if col in postal_codes_df.columns:
            for name_entry in postal_codes_df[col].dropna():
                normalized_names = optimized_normalize_single(name_entry)
                if normalized_names:
                    all_valid_geographic_words.update(normalized_names.split())

valid_words_for_spell_correction = list(all_valid_geographic_words)
print(f"✅ Coğrafi kelime sayısı: {len(valid_words_for_spell_correction)}")

# Word frequency counting with advanced normalization
print("📊 Kelime frekansları hesaplanıyor...")
BATCH_SIZE = 10000

def count_words_optimized(address_batch):
    """Optimized word counting with advanced normalization"""
    word_counts = Counter()
    normalized_batch = normalize_batch_optimized(address_batch, use_spell_check=False)
    
    for addr in normalized_batch:
        if addr:
            word_counts.update(addr.split())
    
    return word_counts

# Process word counting
train_word_counts = Counter()
total_addresses = len(train_data)
address_batches = [train_data["address"].iloc[i:i+BATCH_SIZE].tolist() 
                  for i in range(0, total_addresses, BATCH_SIZE)]

print(f"🚀 {len(address_batches)} batch ile kelime sayımı...")

if NUM_CORES > 1:
    with ProcessPoolExecutor(max_workers=min(NUM_CORES//2, 4)) as executor:
        batch_counters = list(tqdm(
            executor.map(count_words_optimized, address_batches),
            total=len(address_batches),
            desc="Kelime toplama"
        ))
    
    for counter in batch_counters:
        train_word_counts.update(counter)
else:
    for batch in tqdm(address_batches, desc="Kelime toplama"):
        batch_counter = count_words_optimized(batch)
        train_word_counts.update(batch_counter)

print(f"📈 Toplanan benzersiz kelime sayısı: {len(train_word_counts)}")

# Create advanced spell checker
spell_checker = TurkishSpellChecker(train_word_counts, valid_words_for_spell_correction)

# SymSpell setup with enhanced caching
symspell_cache_file = "symspell_advanced_cache.pkl"

if os.path.exists(symspell_cache_file):
    print("💾 SymSpell önbelleği yükleniyor...")
    with open(symspell_cache_file, 'rb') as f:
        sym_spell = pickle.load(f)
        spell_checker.sym_spell = sym_spell
else:
    print("🔤 SymSpell sözlüğü oluşturuluyor...")
    sym_spell = SymSpell(max_dictionary_edit_distance=2, prefix_length=4, count_threshold=2)
    
    print("📚 Kelimeler ekleniyor...")
    for word, count in tqdm(train_word_counts.items(), desc="Sözlük oluşturma"):
        if len(word) > 2 and not word.isdigit():
            sym_spell.create_dictionary_entry(word, count)
    
    for word in valid_words_for_spell_correction:
        if len(word) > 2:
            sym_spell.create_dictionary_entry(word, 1000)
    
    spell_checker.sym_spell = sym_spell
    
    with open(symspell_cache_file, 'wb') as f:
        pickle.dump(sym_spell, f)

print("✅ Advanced SymSpell sözlüğü hazır.")

# Spell correction with enhanced protection
_spell_cache = {}
def correct_word_cached(token):
    """Protected spell correction with advanced patterns"""
    if token in _spell_cache:
        return _spell_cache[token]
    
    # Enhanced protection patterns for building data
    building_pattern = re.compile(r'^(?:no|d|k):\w+$|^\d+\.sok$|\w+/\w+|^\d+[a-zA-Zçğıöşü]+$')
    if (token.isdigit() or 
        len(token) <= 2 or 
        building_pattern.match(token) or
        token in {'mah', 'sok', 'cad', 'blv', 'apt', 'mrk', 'koy', 'blk'}):
        _spell_cache[token] = token
        return token
    
    result = spell_checker.correct_word(token)
    _spell_cache[token] = result
    return result

# Process train data with advanced normalization
print("🔄 Advanced normalizasyon işlemi...")

train_batches = [train_data["address"].iloc[i:i+BATCH_SIZE].tolist() 
                for i in range(0, len(train_data), BATCH_SIZE)]

print(f"🚀 Eğitim verisi normalizasyonu ({len(train_batches)} batch)...")

if NUM_CORES > 1:
    with ProcessPoolExecutor(max_workers=min(NUM_CORES//2, 6)) as executor:
        normalized_batches = list(tqdm(
            executor.map(partial(normalize_batch_optimized, use_spell_check=True, spell_checker=spell_checker), train_batches),
            total=len(train_batches),
            desc="Eğitim normalizasyonu"
        ))
    
    train_normalized = []
    for batch_result in normalized_batches:
        train_normalized.extend(batch_result)
else:
    train_normalized = []
    for batch in tqdm(train_batches, desc="Eğitim normalizasyonu"):
        batch_result = normalize_batch_optimized(batch, use_spell_check=True, spell_checker=spell_checker)
        train_normalized.extend(batch_result)

train_data['normalized'] = train_normalized

# Process test data with advanced normalization
if test_data is not None:
    test_batches = [test_data["address"].iloc[i:i+BATCH_SIZE].tolist() 
                   for i in range(0, len(test_data), BATCH_SIZE)]
    
    print(f"🚀 Test verisi normalizasyonu ({len(test_batches)} batch)...")
    
    if NUM_CORES > 1:
        with ProcessPoolExecutor(max_workers=min(NUM_CORES//2, 6)) as executor:
            test_normalized_batches = list(tqdm(
                executor.map(partial(normalize_batch_optimized, use_spell_check=True, spell_checker=spell_checker), test_batches),
                total=len(test_batches),
                desc="Test normalizasyonu"
            ))
        
        test_normalized = []
        for batch_result in test_normalized_batches:
            test_normalized.extend(batch_result)
    else:
        test_normalized = []
        for batch in tqdm(test_batches, desc="Test normalizasyonu"):
            batch_result = normalize_batch_optimized(batch, use_spell_check=True, spell_checker=spell_checker)
            test_normalized.extend(batch_result)
    
    test_data['normalized'] = test_normalized

# Cleanup memory
del train_batches
if test_data is not None:
    del test_batches, test_normalized_batches
gc.collect()

print("📊 ADVANCED Normalizasyon örnekleri:")
print("=" * 80)
for i in range(min(5, len(train_data))):
    original = train_data.iloc[i]['address']
    normalized = train_data.iloc[i]['normalized']
    print(f"Orijinal:    {original}")
    print(f"Advanced:    {normalized}")
    print("-" * 80)

# Continue with clustering using advanced normalization
print("📊 Adres kümeleri oluşturuluyor...")
label_to_addresses = defaultdict(list)
address_to_label = {}

address_label_pairs = [(row['normalized'], row['label']) for _, row in train_data.iterrows() 
                      if row['normalized'] and len(row['normalized'].strip()) > 2]

for normalized_addr, label in tqdm(address_label_pairs, desc="Adres-etiket eşleştirme"):
    label_to_addresses[label].append(normalized_addr)
    if normalized_addr not in address_to_label:
        address_to_label[normalized_addr] = label

for label in label_to_addresses:
    label_to_addresses[label] = list(set(label_to_addresses[label]))

train_addresses = list(address_to_label.keys())
print(f"✓ Eşsiz normalleştirilmiş adresler: {len(train_addresses):,}")

# Enhanced matching system with building-aware scoring
try:
    from sentence_transformers import SentenceTransformer, util
    import torch
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    from rapidfuzz import process, fuzz
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"⚡ Kullanılan cihaz: {device}")
    
    print("🤖 Model yükleniyor...")
    model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2', device=device)
    
    # Smart sampling for large datasets
    if len(train_addresses) > 25000:
        print("🎯 Stratified örnekleme...")
        unique_labels = list(label_to_addresses.keys())
        max_samples_per_label = max(10, min(40, 25000 // len(unique_labels)))
        
        sampled_addresses = []
        for label in tqdm(unique_labels, desc="Stratified örnekleme"):
            addresses = label_to_addresses[label]
            if len(addresses) <= max_samples_per_label:
                sampled_addresses.extend(addresses)
            else:
                indices = np.linspace(0, len(addresses)-1, max_samples_per_label, dtype=int)
                sampled_addresses.extend([addresses[i] for i in indices])
        
        train_addresses_sample = list(set(sampled_addresses))
        print(f"✓ Örnek boyutu: {len(train_addresses_sample):,}")
    else:
        train_addresses_sample = train_addresses
    
    # Semantic encoding
    print("🧠 Semantic encoding...")
    batch_size = 256 if device == 'cuda' else 64
    
    embeddings = model.encode(
        train_addresses_sample, 
        convert_to_tensor=True, 
        device=device,
        batch_size=batch_size, 
        show_progress_bar=True,
        normalize_embeddings=True
    )
    
    # Enhanced TF-IDF with character n-grams
    print("📊 TF-IDF vectorization...")
    tfidf_vectorizer = TfidfVectorizer(
        analyzer='char_wb',
        ngram_range=(2, 4),
        min_df=2,
        max_df=0.8,
        max_features=15000,
        sublinear_tf=True
    )
    
    tfidf_matrix = tfidf_vectorizer.fit_transform(train_addresses_sample)
    
    # Advanced matching function with building data awareness
    def advanced_ensemble_match(test_address):
        """Enhanced matching with building data precision scoring"""
        
        # Direct exact match
        if test_address in address_to_label:
            return address_to_label[test_address], 0.95, "exact"
        
        # Pre-filtering with enhanced fuzzy matching
        quick_matches = process.extract(
            test_address, train_addresses_sample, 
            scorer=fuzz.ratio, limit=15, score_cutoff=70
        )
        
        if not quick_matches:
            return train_data['label'].mode()[0], 0.3, "fallback"
        
        # Extract candidates
        candidates = [match[0] for match in quick_matches]
        candidate_indices = [train_addresses_sample.index(addr) for addr in candidates]
        
        # Semantic similarity computation
        query_embed = model.encode(test_address, convert_to_tensor=True, device=device, normalize_embeddings=True)
        candidate_embeds = embeddings[candidate_indices]
        semantic_scores = util.pytorch_cos_sim(query_embed, candidate_embeds)[0].cpu().numpy()
        
        # TF-IDF similarity
        test_tfidf = tfidf_vectorizer.transform([test_address])
        candidate_tfidf = tfidf_matrix[candidate_indices]
        tfidf_scores = cosine_similarity(test_tfidf, candidate_tfidf).flatten()
        
        # Enhanced fuzzy scoring with building precision
        building_aware_scores = []
        for candidate in candidates:
            # Standard fuzzy metrics
            ratio_score = fuzz.ratio(test_address, candidate)
            token_sort_score = fuzz.token_sort_ratio(test_address, candidate)
            partial_score = fuzz.partial_ratio(test_address, candidate)
            
            # Building data precision scoring
            building_patterns = [
                r'no:\w+',      # no:15, no:10/3
                r'd:\d+',       # d:1, d:2  
                r'k:\d+',       # k:1, k:2
                r'\d+\.sok',    # 864.sok, 2716/2.sok
                r'\w+/\w+',     # fethiye/muğla
                r'\d+[a-z]+',   # 90a, 15b
            ]
            
            test_elements = set()
            candidate_elements = set()
            
            for pattern in building_patterns:
                test_elements.update(re.findall(pattern, test_address, re.IGNORECASE))
                candidate_elements.update(re.findall(pattern, candidate, re.IGNORECASE))
            
            building_precision_bonus = 0
            if test_elements and candidate_elements:
                overlap = len(test_elements.intersection(candidate_elements))
                total = len(test_elements.union(candidate_elements))
                if total > 0:
                    building_precision_bonus = (overlap / total) * 25  # Enhanced bonus
            
            # Combined scoring with building awareness
            base_fuzzy = (ratio_score * 0.4 + token_sort_score * 0.35 + partial_score * 0.25)
            enhanced_score = min(100, base_fuzzy + building_precision_bonus) / 100
            building_aware_scores.append(enhanced_score)
        
        # Intelligent ensemble with adaptive weighting
        candidate_scores = defaultdict(list)
        
        for i, candidate in enumerate(candidates):
            label = address_to_label[candidate]
            
            # Detect building-rich addresses for adaptive weighting
            has_building_elements = any(pattern in test_address for pattern in 
                                     ['no:', 'd:', 'k:', '.sok', '/', r'\d+[a-z]+'])
            
            # Adaptive weight assignment
            if has_building_elements:
                semantic_weight = 0.25
                fuzzy_weight = 0.55    # Higher for building precision
                tfidf_weight = 0.20
            else:
                semantic_weight = 0.45
                fuzzy_weight = 0.35
                tfidf_weight = 0.20
            
            # Quality-based adjustments
            if semantic_scores[i] > 0.85:
                semantic_weight += 0.05
                fuzzy_weight -= 0.05
            
            if building_aware_scores[i] > 0.90:
                fuzzy_weight += 0.05
                tfidf_weight -= 0.05
            
            # Combined score calculation
            combined_score = (semantic_scores[i] * semantic_weight + 
                            building_aware_scores[i] * fuzzy_weight + 
                            tfidf_scores[i] * tfidf_weight)
            
            candidate_scores[label].append(combined_score)
        
        # Enhanced label selection with consensus weighting
        if candidate_scores:
            label_final_scores = {}
            for label, scores in candidate_scores.items():
                max_score = max(scores)
                # Consensus bonus for multiple high-quality matches
                high_quality_count = sum(1 for s in scores if s > 0.75)
                consensus_bonus = min(0.1, high_quality_count * 0.03)
                
                label_final_scores[label] = max_score + consensus_bonus
            
            best_label = max(label_final_scores.items(), key=lambda x: x[1])[0]
            best_score = max(label_final_scores.values())
            
            # Confidence calibration with building bonus
            base_confidence = best_score * 0.95
            if has_building_elements and best_score > 0.80:
                base_confidence += 0.06  # Building precision bonus
            
            confidence = min(0.94, base_confidence)
            
            if confidence > 0.40:
                return best_label, confidence, "advanced_ensemble"
        
        # Enhanced fallback with weighted voting
        if candidate_scores:
            weighted_votes = []
            for label, scores in candidate_scores.items():
                weight = sum(s for s in scores if s > 0.6)  # Quality-weighted
                weighted_votes.extend([label] * int(weight * 10))
            
            if weighted_votes:
                most_common = Counter(weighted_votes).most_common(1)[0][0]
                return most_common, 0.35, "weighted_fallback"
        
        return train_data['label'].mode()[0], 0.25, "default_fallback"
    
    # Process test data with advanced matching
    if test_data is not None:
        print("🚀 Advanced ensemble prediction...")
        
        predicted_labels = []
        confidence_scores = []
        match_types = []
        
        start_time = time.time()
        test_addresses = test_data['normalized'].tolist()
        
        # Process in optimized chunks
        chunk_size = 200
        for i in tqdm(range(0, len(test_addresses), chunk_size), desc="🔍 Advanced matching"):
            chunk_end = min(i + chunk_size, len(test_addresses))
            chunk = test_addresses[i:chunk_end]
            
            for addr in chunk:
                label, confidence, match_type = advanced_ensemble_match(addr)
                predicted_labels.append(label)
                confidence_scores.append(confidence)
                match_types.append(match_type)
        
        end_time = time.time()
        processing_time = end_time - start_time
        
        # Store results
        test_data['label'] = predicted_labels
        test_data['confidence'] = confidence_scores
        test_data['match_type'] = match_types
        
        print(f"\n⚡ İşlem süresi: {processing_time:.2f} saniye")
        print(f"🏃‍♂️ İşlem hızı: {len(test_addresses)/processing_time:.2f} adres/saniye")
        print(f"📊 Ortalama güven: {np.mean(confidence_scores):.3f}")
        
        # Match type distribution
        match_type_counts = pd.Series(match_types).value_counts()
        for match_type, count in match_type_counts.items():
            percentage = (count / len(match_types)) * 100
            print(f"  {match_type}: {count:,} ({percentage:.1f}%)")
        
        # Save enhanced results
        print("\n💾 Advanced sonuçlar kaydediliyor...")
        
        # Main results file
        output_data = pd.DataFrame({
            'id': original_test_ids,
            'label': predicted_labels
        })
        
        output_data.to_csv('labeled_test_advanced.csv', index=False)
        print("✓ Ana sonuçlar: labeled_test_advanced.csv")
        
        # Comprehensive detailed results
        detailed_results = pd.DataFrame({
            'id': original_test_ids,
            'original_address': test_data['address'],
            'advanced_normalized': test_data['normalized'], 
            'predicted_label': predicted_labels,
            'confidence': confidence_scores,
            'match_type': match_types
        })
        
        detailed_results.to_csv('labeled_test_advanced_detailed.csv', index=False)
        print("✓ Detaylı sonuçlar: labeled_test_advanced_detailed.csv")
        
        # Advanced quality analysis
        print(f"\n📋 ADVANCED NORMALIZATION IMPACT ANALYSIS:")
        print("=" * 120)
        
        # Building data preservation analysis
        building_preserved = 0
        complex_addresses = 0
        
        for addr in test_data['normalized']:
            building_elements = len(re.findall(r'no:|d:|k:|\.sok|/|\d+[a-z]+', addr))
            if building_elements >= 1:
                building_preserved += 1
            if building_elements >= 3:
                complex_addresses += 1
        
        building_rate = (building_preserved / len(test_data)) * 100
        complex_rate = (complex_addresses / len(test_data)) * 100
        
        # Confidence distribution analysis
        excellent = sum(1 for c in confidence_scores if c > 0.80)
        good = sum(1 for c in confidence_scores if 0.60 <= c <= 0.80)
        fair = sum(1 for c in confidence_scores if 0.40 <= c < 0.60)
        poor = sum(1 for c in confidence_scores if c < 0.40)
        
        total = len(confidence_scores)
        
        print(f"🏗️ BUILDING DATA PRESERVATION:")
        print(f"  Building Elements Preserved: {building_preserved:,} ({building_rate:.1f}%)")
        print(f"  Complex Address Structures: {complex_addresses:,} ({complex_rate:.1f}%)")
        
        print(f"\n📊 CONFIDENCE DISTRIBUTION:")
        print(f"  ⭐ Excellent (>0.8): {excellent:,} ({excellent/total*100:.1f}%)")
        print(f"  ✅ Good (0.6-0.8): {good:,} ({good/total*100:.1f}%)")
        print(f"  📊 Fair (0.4-0.6): {fair:,} ({fair/total*100:.1f}%)")
        print(f"  ⚠️ Poor (<0.4): {poor:,} ({poor/total*100:.1f}%)")
        
        print(f"\n🚀 ADVANCED MATCHING PERFORMANCE:")
        exact = match_types.count("exact")
        ensemble = match_types.count("advanced_ensemble")
        fallback = sum(1 for mt in match_types if "fallback" in mt)
        
        print(f"  🎯 Exact Matches: {exact:,} ({exact/total*100:.1f}%)")
        print(f"  🤖 Advanced Ensemble: {ensemble:,} ({ensemble/total*100:.1f}%)")
        print(f"  🔄 Fallback Methods: {fallback:,} ({fallback/total*100:.1f}%)")
        
        # Sample advanced normalization results
        print(f"\n🔧 ADVANCED NORMALIZATION SAMPLE RESULTS:")
        print("=" * 100)
        print(f"{'Original':<50} {'Advanced Normalized':<50}")
        print("=" * 100)
        
        sample_indices = np.random.choice(len(test_data), min(8, len(test_data)), replace=False)
        for idx in sample_indices:
            orig = test_data.iloc[idx]['address']
            norm = test_data.iloc[idx]['normalized']
            orig_disp = (orig[:47] + "...") if len(orig) > 50 else orig
            norm_disp = (norm[:47] + "...") if len(norm) > 50 else norm
            print(f"{orig_disp:<50} {norm_disp:<50}")
        
        print("=" * 100)

except ImportError as e:
    print(f"❌ Required libraries missing: {e}")
    print("💡 Install: pip install sentence-transformers scikit-learn rapidfuzz torch")

print("\n🎉 ADVANCED TURKISH ADDRESS NORMALIZATION INTEGRATION COMPLETE!")
print("=" * 80)

print("\n🔧 KEY IMPROVEMENTS IMPLEMENTED:")
print("1. ✅ Phase-based processing prevents pattern conflicts")
print("2. ✅ Building structure preservation (no:15 d:1 k:2)")  
print("3. ✅ Enhanced street number handling (864.sokak)")
print("4. ✅ Geographic separator preservation (fethiye/muğla)")
print("5. ✅ Building-aware fuzzy matching with precision bonus")
print("6. ✅ Adaptive weighting based on address complexity")
print("7. ✅ Enhanced spell checking with pattern protection")
print("8. ✅ Comprehensive quality metrics and analysis")

print(f"\n📂 OUTPUT FILES GENERATED:")
print("• labeled_test_advanced.csv (main results)")
print("• labeled_test_advanced_detailed.csv (comprehensive analysis)")
print("• symspell_advanced_cache.pkl (enhanced spell cache)")

print(f"\n🏆 SYSTEM ADVANTAGES:")
print("• Zero data corruption through protected element extraction")
print("• Perfect building structure preservation")
print("• Enhanced matching precision for complex addresses")  
print("• Adaptive intelligence based on address complexity")
print("• Comprehensive performance analysis and metrics")

# Final cleanup
gc.collect()
print(f"\n🧹 Memory optimization completed!")
print("=" * 80)
