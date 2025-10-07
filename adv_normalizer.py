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

# NEED MORE ADVANCED ERROR AND SPELLING CHECKING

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

def advanced_post_normalize(address):
    """
    Final post-processing step to ensure proper token separation.
    This should be applied AFTER the main normalization.
    """
    if pd.isna(address) or not str(address).strip():
        return ""
        
    addr = str(address).lower()
    
    # 1. Standardize abbreviations - UPDATE kat to kt and daire to dr
    addr = re.sub(r'\bmahallesi\b', 'mah', addr)
    addr = re.sub(r'\bsokak\b', 'sok', addr)
    addr = re.sub(r'\bcadde\b', 'cad', addr)
    addr = re.sub(r'\bapartmanı\b', 'apt', addr)
    addr = re.sub(r'\bblok\b', 'blk', addr)
    addr = re.sub(r'\bkat\b', 'kt', addr)      # CHANGE: k to kt
    addr = re.sub(r'\bdaire\b', 'dr', addr)    # CHANGE: d to dr
    
    # 2. CRITICAL: Ensure space between numbers and letters
    addr = re.sub(r'(\d)([a-zçğıöşü])', r'\1 \2', addr)
    addr = re.sub(r'([a-zçğıöşü])(\d)', r'\1 \2', addr)
    
    # 3. Clean punctuation and whitespace
    addr = re.sub(r'[.,:]', ' ', addr)
    addr = re.sub(r'\s+', ' ', addr).strip()
    
    return addr

class ImprovedTurkishAddressNormalizer:
    """
    Improved Turkish address normalization system with cleaner output
    """
    
    def __init__(self):
        self.setup_patterns()
        self.setup_mappings()
        
    def setup_patterns(self):
        """Initialize all regex patterns with proper handling"""
        
        # Building structure patterns (most specific first)
        self.building_patterns = {
            # Complete building info: no:15/3 d:2 k:5
            'building_with_parts': re.compile(
                r'\b(?:no|n)[:\.]?\s*(\d+(?:[/\-]\d+)*[a-zA-ZçğıöşüÇĞIÖŞÜ]*)\s*'
                r'(?:(?:d|daire|apartman|apt)[:\.]?\s*(\d+(?:[a-zA-Z])*))?\s*'
                r'(?:(?:k|kat|kata)[:\.]?\s*(\d+))?', 
                re.IGNORECASE
            ),
            
            # Street numbers: 1013 sokak -> 1013sok
            'street_number': re.compile(
                r'\b(\d+(?:/\d+)*(?:\.\d+)*)\s+(?:sok|sokak|sokağı|sk)\b', 
                re.IGNORECASE
            ),
            
            # Building codes: 90A, 15B
            'building_code': re.compile(r'\b(\d+)([a-zA-ZçğıöşüÇĞIÖŞÜ]+)\b(?!\s*(?:sok|sk|cad|cd))'),
            
            # Daire/Kat standalone patterns
            'standalone_daire': re.compile(r'\b(?:d|daire)[:\.]?\s*(\d+)\b', re.IGNORECASE),
            'standalone_kat': re.compile(r'\b(?:k|kat)[:\.]?\s*(\d+)\b', re.IGNORECASE),
        }
        
        # Geographic patterns
        self.geo_patterns = {
            'geo_separator': re.compile(r'(\w+)\s*/\s*(\w+)'),
            'postal_code': re.compile(r'\b(\d{5})\b'),
        }
        
        # Standardization patterns
        self.standardization_patterns = {
            'mahalle': re.compile(r'\b(?:mah|mh|mahal|mahallesi|mahalle)\b\.?', re.IGNORECASE),
            'cadde': re.compile(r'\b(?:cadde|cad|cd|caddesi)\b', re.IGNORECASE),
            'sokak': re.compile(r'\b(?:sok|sk|sokağı|sokagi)\b', re.IGNORECASE),
            'apartman': re.compile(r'\b(?:apt|ap|apartman|apartmanı|aprt)\b\.?', re.IGNORECASE),
            'bulvar': re.compile(r'\b(?:blv|bulv|bulvar|bulvarı)\b\.?', re.IGNORECASE),
            'merkez': re.compile(r'\b(?:merkez|mrkz|mrk)\b\.?', re.IGNORECASE),
            'koy': re.compile(r'\b(?:köy|koy|köyü)\b\.?', re.IGNORECASE),
            'blok': re.compile(r'\b(?:blok|block|blk)\b\.?', re.IGNORECASE),
        }
        
        # Cleaning patterns
        self.cleaning_patterns = {
            'parentheses': re.compile(r'\((.*?)\)'),
            'brackets': re.compile(r'\[(.*?)\]'),
            'whitespace': re.compile(r'\s+'),
            'repeated_words': re.compile(r'\b(\w+)\s+\1\b', re.IGNORECASE),
            'punctuation_clean': re.compile(r'[^\w\sçğıöşüâîû/\-]'),
            'multiple_slashes': re.compile(r'/+'),
            'trailing_punctuation': re.compile(r'[,\.:;]+$'),
        }
        
    def setup_mappings(self):
        """Setup character and word mappings"""
        
        # Turkish character normalization (unchanged)
        self.turkish_char_map = str.maketrans({
            'İ': 'i', 'I': 'ı', 'Ğ': 'ğ', 'Ü': 'ü', 
            'Ş': 'ş', 'Ö': 'ö', 'Ç': 'ç',
            'Â': 'a', 'Î': 'i', 'Û': 'u'
        })
        
        # Standard replacements - CHANGE k to kt and d to dr
        self.standard_replacements = {
            'mahallesi': 'mah',
            'mahalle': 'mah',
            'sokak': 'sok',
            'sokağı': 'sok',
            'cadde': 'cad', 
            'caddesi': 'cad',
            'apartmanı': 'apt',
            'apartman': 'apt',
            'bulvarı': 'blv',
            'bulvar': 'blv',
            'merkez': 'mrk',
            'köyü': 'koy',
            'köy': 'koy',
            'blok': 'blk',
            'block': 'blk'
        }
        
        # Stop words to remove (unchanged)
        self.stop_words = {
            've', 'ile', 'için', 'kadar', 'gibi', 'olarak', 'üzere', 
            'de', 'da', 'den', 'dan', 'nin', 'nın', 'nun', 'nün', 
            'ki', 'bir', 'bu', 'şu', 'o', 'ise', 'var', 'yok', 'olan'
        }
        
        # Always preserve these important address components - ADD kt and dr
        self.preserve_words = {
            'mah', 'sok', 'cad', 'blv', 'apt', 'mrk', 'koy', 'blk', 'kt', 'dr',
            'sit', 'sitesi', 'evleri', 'konutları', 'lojmanları', 'osb', 
            'merkezi', 'hastanesi', 'okulu', 'lisesi', 'atölyesi',
            'mtal', 'meslek', 'teknik', 'anadolu'
        }
    
    def clean_building_numbers(self, text):
        """Clean and standardize building number patterns"""
        
        # Handle building info with parts (no:15 d:2 k:3) - CHANGE to kt and dr
        def replace_building_parts(match):
            full_match = match.group(0)
            no, daire, kat = match.groups()
            
            parts = []
            if no:
                parts.append(f"no{no}")
            if daire:
                parts.append(f"dr{daire}")  # CHANGE: d to dr
            if kat:
                parts.append(f"kt{kat}")    # CHANGE: k to kt
            
            return " ".join(parts) if parts else full_match
        
        text = self.building_patterns['building_with_parts'].sub(replace_building_parts, text)
        
        # Handle standalone daire patterns - CHANGE to dr
        text = self.building_patterns['standalone_daire'].sub(r'dr\1', text)  # CHANGE: d to dr
        
        # Handle standalone kat patterns - CHANGE to kt  
        text = self.building_patterns['standalone_kat'].sub(r'kt\1', text)    # CHANGE: k to kt
        
        # Handle street numbers (1013 sokak -> 1013sok) - UNCHANGED
        text = self.building_patterns['street_number'].sub(r'\1sok', text)
        
        # Handle building codes (90A -> 90a) - UNCHANGED
        def replace_building_code(match):
            num, letter = match.groups()
            return f"{num}{letter.lower()}"
        
        text = self.building_patterns['building_code'].sub(replace_building_code, text)
        
        return text
    
    def clean_geographic_info(self, text):
        """Clean geographic separators and postal codes"""
        
        # Handle geographic separators (City/Province)
        def replace_geo_separator(match):
            city, province = match.groups()
            return f"{city.lower()}/{province.lower()}"
        
        text = self.geo_patterns['geo_separator'].sub(replace_geo_separator, text)
        
        # Keep postal codes as-is but ensure they're properly spaced
        text = self.geo_patterns['postal_code'].sub(r' \1 ', text)
        
        return text
    
    def apply_standardization(self, text):
        """Apply Turkish character normalization and standardizations"""
        
        # Apply Turkish character normalization first
        text = text.translate(self.turkish_char_map)
        text = text.lower()
        
        # Apply address type standardizations
        for pattern_name, pattern in self.standardization_patterns.items():
            if pattern_name in self.standard_replacements:
                text = pattern.sub(self.standard_replacements[pattern_name], text)
            else:
                # For patterns without specific replacements, use the pattern name
                text = pattern.sub(pattern_name, text)
        
        return text
    
    def intelligent_token_filtering(self, tokens):
        """Apply intelligent filtering while preserving critical elements"""
        
        filtered_tokens = []
        
        for i, token in enumerate(tokens):
            # Skip empty tokens
            if not token.strip():
                continue
            
            # Always preserve important address components - ADD kt and dr
            if token in self.preserve_words:
                filtered_tokens.append(token)
                continue
                
            # Always preserve numbers and building codes
            if token.isdigit() or re.match(r'^\d+[a-z]*$', token):
                filtered_tokens.append(token)
                continue
            
            # Always preserve building info patterns - UPDATE to kt and dr
            if re.match(r'^(no\d+|dr\d+|kt\d+|\d+sok)$', token):  # CHANGE: d to dr, k to kt
                filtered_tokens.append(token)
                continue
            
            # Preserve geographic patterns
            if re.match(r'^\w+/\w+$', token):
                filtered_tokens.append(token)
                continue
            
            # Remove stop words unless they're part of compound terms
            if token in self.stop_words:
                # Check if it's part of a compound
                if (i < len(tokens) - 1 and 
                    (tokens[i+1] in self.preserve_words or tokens[i+1].isdigit())):
                    filtered_tokens.append(token)
                continue
            
            # Preserve meaningful words (length > 2, not pure punctuation)
            if len(token) > 2 and re.match(r'\w', token):
                filtered_tokens.append(token)
                continue
            
            # Preserve single letters in building context (a blk, b blk)
            if (len(token) == 1 and token.isalpha() and 
                i < len(tokens) - 1 and tokens[i+1] in ['blk', 'blok']):
                filtered_tokens.append(token)
                continue
        
        return filtered_tokens
    
    def final_cleanup(self, text):
        """Final cleanup and formatting"""
        
        # Fix common spacing issues around building numbers - UPDATE to kt and dr
        text = re.sub(r'no(\d+)/(\d+)([a-z]+)', r'no\1/\2 \3', text)  # no8/9menteşe -> no8/9 menteşe
        text = re.sub(r'(\d+)sok([a-z]+)', r'\1sok \2', text)  # 1469sok.no -> 1469sok no
        text = re.sub(r'dr(\d+)([a-z]+)', r'dr\1 \2', text)    # CHANGE: d to dr - dr3kahramanlar -> dr3 kahramanlar
        text = re.sub(r'kt(\d+)([a-z]+)', r'kt\1 \2', text)    # CHANGE: k to kt - kt2d -> kt2 d
        
        # Clean up geographic separators spacing
        text = re.sub(r'([a-z]+)/(\s*)([iı])\s*([a-z]+)', r'\1/\3\4', text)  # /i zmir -> /izmir
        
        # Remove trailing commas and periods
        text = self.cleaning_patterns['trailing_punctuation'].sub('', text)
        
        # Final whitespace cleanup
        text = self.cleaning_patterns['whitespace'].sub(' ', text).strip()
        
        return text
    
    def normalize_single_address(self, address_text):
        """
        Main normalization function with improved cleaning
        """
        if pd.isna(address_text) or not str(address_text).strip():
            return ""
        
        text = str(address_text).strip()
        
        # PHASE 1: Extract meaningful parentheses content
        parentheses_content = []
        paren_matches = self.cleaning_patterns['parentheses'].findall(text)
        for match in paren_matches:
            if match.strip() and len(match.strip()) > 3:
                # Only keep meaningful short additions
                clean_match = match.strip().lower()
                if len(clean_match.split()) <= 4:  # Keep short, meaningful additions
                    parentheses_content.append(clean_match)
        
        # Remove parentheses and brackets
        text = self.cleaning_patterns['parentheses'].sub(' ', text)
        text = self.cleaning_patterns['brackets'].sub(' ', text)
        
        # PHASE 2: Clean building numbers and codes
        text = self.clean_building_numbers(text)
        
        # PHASE 3: Clean geographic information
        text = self.clean_geographic_info(text)
        
        # PHASE 4: Apply general standardization
        text = self.apply_standardization(text)
        
        # PHASE 5: Clean punctuation (preserve important separators)
        text = self.cleaning_patterns['punctuation_clean'].sub(' ', text)
        text = self.cleaning_patterns['multiple_slashes'].sub('/', text)
        
        # PHASE 6: Normalize whitespace
        text = self.cleaning_patterns['whitespace'].sub(' ', text).strip()
        
        # PHASE 7: Remove repeated words
        text = self.cleaning_patterns['repeated_words'].sub(r'\1', text)
        
        # PHASE 8: Intelligent token filtering
        tokens = text.split()
        filtered_tokens = self.intelligent_token_filtering(tokens)
        
        # PHASE 9: Join tokens and add parentheses content
        result = ' '.join(filtered_tokens)
        
        # Add back meaningful parentheses content
        if parentheses_content:
            result = result + ' ' + ' '.join(parentheses_content)
        
        # PHASE 10: Final cleanup and formatting
        result = self.final_cleanup(result)
        
        return result if result else text.strip()

# Integration functions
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
            re.compile(r'^no\w+$'),          # no15, no10/3
            re.compile(r'^d\d+$'),           # d1, d2
            re.compile(r'^k\d+$'),           # k1, k2
            re.compile(r'^\d+sok$'),         # 864sok
            re.compile(r'^\w+/\w+$'),        # fethiye/muğla
            re.compile(r'^\d+[a-z]*$'),      # 90a, 15b
        ]
        
        protected_words = {
            'mah', 'sok', 'cad', 'blv', 'apt', 'mrk', 'koy', 'blk',
            'sit', 'sitesi', 'evleri', 'konutları', 'osb', 'mtal'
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
advanced_normalizer = ImprovedTurkishAddressNormalizer()

# Replace the existing function with the advanced version
def optimized_normalize_single(text):
    return advanced_normalizer.normalize_single_address(text)

# Enhanced batch processing function
def normalize_batch_optimized(addresses_batch, use_spell_check=True, spell_checker=None):
    """Enhanced batch normalization with the advanced system"""
    processor = BatchProcessor(advanced_normalizer, spell_checker)
    return processor.process_batch(addresses_batch, use_spell_check)

print("✅ Advanced normalization system integration completed!")

# Test with sample data to verify integration - FIXED
test_examples = [
    "Menderes mahallesi 1013 sok No.40 Daire.2 Kat.2",
    "250. Sk. No:14 B Blok Kat:5 Daire:14\n3. Halil Atilla Sitesi MANAVKUYU BAYRAKLI İzmir",
    "Karahasanlı mah 2008 sok 800. Yıl konutları b2 blok sevgi apt kat 5 d22 üçler Merkezefendi denizli",
    "Gülbahçe Cd. 12088. Sokak, Gönül Sitesi, No:9/3 GÜLBAHÇE URLA İzmir",
    "Anafartalar Mahallesi 2716/2 Sokak No: 6 Kat: 1 Daire: 1 Çelebi Apartmanı A Blok24"
]

print("\n✅ FIXED NORMALIZATION TEST RESULTS:")
print("=" * 100)
print(f"{'Original Address':<50} {'Fixed Normalized':<50}")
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

print("✅ Fixed SymSpell sözlüğü hazır.")

# Process train data with fixed normalization
print("🔄 Fixed normalizasyon işlemi...")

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

# Process test data with fixed normalization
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

# Save normalized datasets
print("💾 Normalleştirilmiş veriler kaydediliyor...")

print("🔧 Son işlemler uygulanıyor (token ayrımı)...")
train_data['normalized'] = train_data['normalized'].apply(advanced_post_normalize)
test_data['normalized'] = test_data['normalized'].apply(advanced_post_normalize)

# Save train data with normalized addresses
train_output = pd.DataFrame({
    'address': train_data['address'],
    'normalized': train_data['normalized'],
    'label': train_data['label']
})
train_output.to_csv('train_normalized.csv', index=False)
print("✓ Train verisi kaydedildi: train_normalized.csv")

# Save test data with normalized addresses
if test_data is not None:
    test_output = pd.DataFrame({
        'id': original_test_ids,
        'address': test_data['address'],
        'normalized': test_data['normalized']
    })
    test_output.to_csv('test_normalized.csv', index=False)
    print("✓ Test verisi kaydedildi: test_normalized.csv")

# Cleanup memory
del train_batches
if test_data is not None:
    del test_batches, test_normalized_batches
gc.collect()

print("📊 FIXED Normalizasyon örnekleri:")
print("=" * 80)
for i in range(min(5, len(train_data))):
    original = train_data.iloc[i]['address']
    normalized = train_data.iloc[i]['normalized']
    print(f"Orijinal:    {original}")
    print(f"Fixed:       {normalized}")
    print("-" * 80)

print("\n🎉 PART 1 COMPLETE: NORMALIZATION & SPELL CHECKING")
print("=" * 80)
print("Generated Files:")
print("• train_normalized.csv - Training data with normalized addresses")
print("• test_normalized.csv - Test data with normalized addresses")
print("• symspell_advanced_cache.pkl - Spell checking cache")
print("=" * 80)