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

print("📦 Improved Address Matching System - Part 1 (Better Normalization)")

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

# Load geographic data for spell checking
try:
    postal_codes_df = pd.read_csv("turkiye_posta_kodlari.csv")
    geographic_columns = ['il', 'ilçe', 'semt_bucak_belde', 'Mahalle']
    print("✓ Turkey postal codes data loaded")
except FileNotFoundError:
    print("⚠️ turkiye_posta_kodlari.csv not found, continuing without geographic correction")
    postal_codes_df = None
    geographic_columns = []

class ImprovedTurkishAddressNormalizer:
    """
    FIXED: Preserves semantic meaning while normalizing
    """
    
    def __init__(self):
        self.setup_patterns()
        self.setup_mappings()
        
    def setup_patterns(self):
        """Initialize regex patterns with better preservation"""
        
        # Building structure patterns - PRESERVE SEMANTIC MEANING
        self.building_patterns = {
            # Complete building info: no:15/3 daire:2 kat:5
            'building_with_parts': re.compile(
                r'\b(?:no|numara|n)[:\.]?\s*(\d+(?:[/\-]\d+)*[a-zA-ZçğıöşüÇĞIÖŞÜ]*)\s*'
                r'(?:(?:daire|d|apt)[:\.]?\s*(\d+(?:[a-zA-Z])*))?\s*'
                r'(?:(?:kat|k|kata)[:\.]?\s*(\d+))?', 
                re.IGNORECASE
            ),
            
            # Street numbers: 1013 sokak -> 1013 sokak (keep both)
            'street_number': re.compile(
                r'\b(\d+(?:/\d+)*(?:\.\d+)*)\s+(?:sok|sokak|sokağı|sk)\b', 
                re.IGNORECASE
            ),
            
            # Building codes: 90A, 15B
            'building_code': re.compile(r'\b(\d+)([a-zA-ZçğıöşüÇĞIÖŞÜ]+)\b(?!\s*(?:sok|sk|cad|cd))'),
            
            # Daire/Kat standalone patterns - KEEP FULL WORDS
            'standalone_daire': re.compile(r'\b(?:daire|d)[:\.]?\s*(\d+)\b', re.IGNORECASE),
            'standalone_kat': re.compile(r'\b(?:kat|k)[:\.]?\s*(\d+)\b', re.IGNORECASE),
        }
        
        # Geographic patterns
        self.geo_patterns = {
            'geo_separator': re.compile(r'(\w+)\s*/\s*(\w+)'),
            'postal_code': re.compile(r'\b(\d{5})\b'),
        }
        
        # Standardization patterns - PRESERVE MEANING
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
        """Setup character and word mappings - PRESERVE SEMANTICS"""
        
        # Turkish character normalization
        self.turkish_char_map = str.maketrans({
            'İ': 'i', 'I': 'ı', 'Ğ': 'ğ', 'Ü': 'ü', 
            'Ş': 'ş', 'Ö': 'ö', 'Ç': 'ç',
            'Â': 'a', 'Î': 'i', 'Û': 'u'
        })
        
        # FIXED: Preserve semantic meaning - don't over-abbreviate
        self.standard_replacements = {
            'mahallesi': 'mahalle',  # Keep 'mahalle' not 'mah'
            'sokağı': 'sokak',       # Keep 'sokak' not 'sok'
            'caddesi': 'cadde',      # Keep 'cadde' not 'cad'
            'apartmanı': 'apartman', # Keep 'apartman' not 'apt'
            'bulvarı': 'bulvar',     # Keep 'bulvar' not 'blv'
            'köyü': 'koy',
            'blok': 'blok',          # Keep as is
            'block': 'blok'
        }
        
        # Stop words to remove
        self.stop_words = {
            've', 'ile', 'için', 'kadar', 'gibi', 'olarak', 'üzere', 
            'de', 'da', 'den', 'dan', 'nin', 'nın', 'nun', 'nün', 
            'ki', 'bir', 'bu', 'şu', 'o', 'ise', 'var', 'yok', 'olan'
        }
        
        # FIXED: Preserve important semantic tokens
        self.preserve_words = {
            'mahalle', 'sokak', 'cadde', 'bulvar', 'apartman', 'merkez', 'koy', 'blok',
            'daire', 'kat', 'numara', 'no',  # CRITICAL: Keep full words
            'sit', 'sitesi', 'evleri', 'konutları', 'lojmanları', 'osb', 
            'merkezi', 'hastanesi', 'okulu', 'lisesi', 'atölyesi',
            'mtal', 'meslek', 'teknik', 'anadolu'
        }
    
    def clean_building_numbers(self, text):
        """Clean and standardize building number patterns - PRESERVE MEANING"""
        
        # Handle building info with parts - KEEP SEMANTIC TOKENS
        def replace_building_parts(match):
            full_match = match.group(0)
            no, daire, kat = match.groups()
            
            parts = []
            if no:
                parts.append(f"no {no}")     # FIXED: Keep 'no' not just number
            if daire:
                parts.append(f"daire {daire}")  # FIXED: Keep 'daire' not 'd'
            if kat:
                parts.append(f"kat {kat}")      # FIXED: Keep 'kat' not 'k'
            
            return " ".join(parts) if parts else full_match
        
        text = self.building_patterns['building_with_parts'].sub(replace_building_parts, text)
        
        # Handle standalone patterns - PRESERVE SEMANTIC MEANING
        text = self.building_patterns['standalone_daire'].sub(r'daire \1', text)  # Keep 'daire'
        text = self.building_patterns['standalone_kat'].sub(r'kat \1', text)      # Keep 'kat'
        
        # Handle street numbers - PRESERVE BOTH NUMBER AND TYPE
        text = self.building_patterns['street_number'].sub(r'\1 sokak', text)
        
        # Handle building codes (90A -> 90 a)
        def replace_building_code(match):
            num, letter = match.groups()
            return f"{num} {letter.lower()}"  # Separate number and letter
        
        text = self.building_patterns['building_code'].sub(replace_building_code, text)
        
        return text
    
    def clean_geographic_info(self, text):
        """Clean geographic separators and postal codes"""
        
        # Handle geographic separators
        def replace_geo_separator(match):
            city, province = match.groups()
            return f"{city.lower()} {province.lower()}"  # Separate with space, not slash
        
        text = self.geo_patterns['geo_separator'].sub(replace_geo_separator, text)
        
        # Keep postal codes with proper spacing
        text = self.geo_patterns['postal_code'].sub(r' \1 ', text)
        
        return text
    
    def apply_standardization(self, text):
        """Apply Turkish character normalization and standardizations"""
        
        # Apply Turkish character normalization first
        text = text.translate(self.turkish_char_map)
        text = text.lower()
        
        # FIXED: Apply semantic-preserving standardizations
        for pattern_name, pattern in self.standardization_patterns.items():
            replacement = self.standard_replacements.get(pattern_name, pattern_name)
            text = pattern.sub(replacement, text)
        
        return text
    
    def intelligent_token_filtering(self, tokens):
        """FIXED: Less aggressive filtering, preserve semantic tokens"""
        
        filtered_tokens = []
        
        for i, token in enumerate(tokens):
            # Skip empty tokens
            if not token.strip():
                continue
            
            # CRITICAL: Always preserve semantic address components
            if token in self.preserve_words:
                filtered_tokens.append(token)
                continue
                
            # Always preserve numbers and building codes
            if token.isdigit() or re.match(r'^\d+[a-z]*$', token):
                filtered_tokens.append(token)
                continue
            
            # FIXED: Preserve semantic building patterns
            if re.match(r'^(no|daire|kat|\d+)\s*\w*$', token):
                filtered_tokens.append(token)
                continue
            
            # Preserve geographic patterns
            if '/' in token or len(token) > 8:  # Likely place names
                filtered_tokens.append(token)
                continue
            
            # LESS AGGRESSIVE: Remove stop words only if not meaningful in context
            if token in self.stop_words:
                # Keep stop words if they're part of meaningful phrases
                if (i < len(tokens) - 1 and 
                    (tokens[i+1] in self.preserve_words or tokens[i+1].isdigit())):
                    filtered_tokens.append(token)
                continue
            
            # PRESERVE MORE: Keep words of length > 1 (not just > 2)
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
        """Final cleanup - PRESERVE STRUCTURE"""
        
        # LESS AGGRESSIVE: Don't merge tokens too much
        # Fix spacing around important patterns
        text = re.sub(r'no\s*(\d+)', r'no \1', text)
        text = re.sub(r'daire\s*(\d+)', r'daire \1', text)
        text = re.sub(r'kat\s*(\d+)', r'kat \1', text)
        
        # Clean up multiple spaces
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Remove trailing punctuation
        text = self.cleaning_patterns['trailing_punctuation'].sub('', text)
        
        return text
    
    def normalize_single_address(self, address_text):
        """
        FIXED: Main normalization with preserved semantics
        """
        if pd.isna(address_text) or not str(address_text).strip():
            return ""
        
        text = str(address_text).strip()
        
        # PHASE 1: Extract and preserve meaningful parentheses content
        parentheses_content = []
        paren_matches = self.cleaning_patterns['parentheses'].findall(text)
        for match in paren_matches:
            if match.strip() and len(match.strip()) > 2:
                clean_match = match.strip().lower()
                if len(clean_match.split()) <= 3:  # Keep short, meaningful additions
                    parentheses_content.append(clean_match)
        
        # Remove parentheses and brackets
        text = self.cleaning_patterns['parentheses'].sub(' ', text)
        text = self.cleaning_patterns['brackets'].sub(' ', text)
        
        # PHASE 2: FIXED - Clean building numbers while preserving semantics
        text = self.clean_building_numbers(text)
        
        # PHASE 3: Clean geographic information
        text = self.clean_geographic_info(text)
        
        # PHASE 4: Apply SEMANTIC-PRESERVING standardization
        text = self.apply_standardization(text)
        
        # PHASE 5: Gentle punctuation cleaning
        text = self.cleaning_patterns['punctuation_clean'].sub(' ', text)
        text = self.cleaning_patterns['multiple_slashes'].sub(' ', text)  # Convert / to space
        
        # PHASE 6: Normalize whitespace
        text = self.cleaning_patterns['whitespace'].sub(' ', text).strip()
        
        # PHASE 7: Remove repeated words
        text = self.cleaning_patterns['repeated_words'].sub(r'\1', text)
        
        # PHASE 8: LESS AGGRESSIVE token filtering
        tokens = text.split()
        filtered_tokens = self.intelligent_token_filtering(tokens)
        
        # PHASE 9: Join tokens and add back meaningful content
        result = ' '.join(filtered_tokens)
        
        # Add back meaningful parentheses content
        if parentheses_content:
            result = result + ' ' + ' '.join(parentheses_content)
        
        # PHASE 10: Final cleanup
        result = self.final_cleanup(result)
        
        return result if result else text.strip()

# Spell Checker - IMPROVED
class TurkishSpellChecker:
    
    def __init__(self, word_frequencies=None, geographic_words=None):
        self.sym_spell = None
        self.cache = {}
        self.setup_symspell(word_frequencies, geographic_words)
    
    def setup_symspell(self, word_frequencies, geographic_words):
        """Setup SymSpell with Turkish dictionary"""
        try:
            self.sym_spell = SymSpell(max_dictionary_edit_distance=1, prefix_length=4, count_threshold=3)
            
            # Add word frequencies - HIGHER THRESHOLD
            if word_frequencies:
                for word, count in word_frequencies.items():
                    if len(word) > 2 and not word.isdigit() and count >= 3:  # Higher threshold
                        self.sym_spell.create_dictionary_entry(word, count)
            
            # Add geographic words with high frequency
            if geographic_words:
                for word in geographic_words:
                    if len(word) > 2:
                        self.sym_spell.create_dictionary_entry(word, 2000)  # Higher frequency
                        
        except Exception as e:
            print(f"SymSpell setup failed: {e}")
            self.sym_spell = None
    
    def correct_word(self, word):
        """CONSERVATIVE spell correction"""
        if not self.sym_spell or len(word) <= 3:  # Don't correct short words
            return word
            
        if word in self.cache:
            return self.cache[word]
        
        # CONSERVATIVE: Only fix obvious errors
        suggestions = self.sym_spell.lookup(word, Verbosity.CLOSEST, max_edit_distance=1)
        
        if suggestions and suggestions[0].distance == 1 and suggestions[0].count > 50:
            result = suggestions[0].term
        else:
            result = word  # Keep original if not confident
        
        self.cache[word] = result
        return result

# Integration
class BatchProcessor:
    
    def __init__(self, normalizer, spell_checker=None):
        self.normalizer = normalizer
        self.spell_checker = spell_checker
        
    def process_batch(self, address_batch, use_spell_check=False):  # DEFAULT: No spell check
        """Process batch with conservative spell checking"""
        results = []
        
        for addr in address_batch:
            # Apply normalization
            normalized = self.normalizer.normalize_single_address(addr)
            
            # CONSERVATIVE spell checking - only for obvious errors
            if use_spell_check and self.spell_checker and normalized:
                normalized = self.apply_conservative_spell_correction(normalized)
            
            results.append(normalized)
        
        return results
    
    def apply_conservative_spell_correction(self, text):
        """CONSERVATIVE spell correction"""
        if not text:
            return text
            
        tokens = text.split()
        corrected_tokens = []
        
        # EXPANDED protection patterns
        protected_patterns = [
            re.compile(r'^no\s*\w+$'),         # no 15, no 10/3
            re.compile(r'^daire\s*\d+$'),      # daire 1, daire 2
            re.compile(r'^kat\s*\d+$'),        # kat 1, kat 2
            re.compile(r'^\d+\s*sokak$'),      # 864 sokak
            re.compile(r'^\w+\s+\w+$'),        # geographic names
            re.compile(r'^\d+[a-z]*$'),        # 90a, 15b
        ]
        
        protected_words = {
            'mahalle', 'sokak', 'cadde', 'bulvar', 'apartman', 'merkez', 'koy', 'blok',
            'daire', 'kat', 'no', 'sit', 'sitesi', 'evleri', 'konutları', 'osb'
        }
        
        for token in tokens:
            # CONSERVATIVE: Protect more patterns
            should_protect = (
                any(pattern.match(token) for pattern in protected_patterns) or
                token in protected_words or
                token.isdigit() or
                len(token) <= 3 or  # Protect short words
                token.isupper()     # Protect acronyms
            )
            
            if should_protect:
                corrected_tokens.append(token)
            else:
                # Conservative spell correction
                corrected = self.spell_checker.correct_word(token) if self.spell_checker else token
                corrected_tokens.append(corrected)
        
        return ' '.join(corrected_tokens)

# Main execution
print("🚀 Initializing IMPROVED normalization system...")

# Create the improved normalizer
improved_normalizer = ImprovedTurkishAddressNormalizer()

# Enhanced batch processing
def normalize_batch_improved(addresses_batch, use_spell_check=False, spell_checker=None):
    """Enhanced batch normalization with improved system"""
    processor = BatchProcessor(improved_normalizer, spell_checker)
    return processor.process_batch(addresses_batch, use_spell_check)

print("✅ Improved normalization system ready!")

# Test with examples
test_examples = [
    "Menderes mahallesi 1013 sok No.40 Daire.2 Kat.2",
    "250. Sk. No:14 B Blok Kat:5 Daire:14\n3. Halil Atilla Sitesi MANAVKUYU BAYRAKLI İzmir",
    "Karahasanlı mah 2008 sok 800. Yıl konutları b2 blok sevgi apt kat 5 d22 üçler Merkezefendi denizli"
]

print("\n📝 IMPROVED NORMALIZATION TEST:")
print("=" * 120)
print(f"{'Original':<50} {'Improved Normalized':<50}")
print("=" * 120)

for example in test_examples[:3]:  # Show first 3
    normalized = improved_normalizer.normalize_single_address(example)
    orig_short = (example[:47] + "...") if len(example) > 50 else example
    norm_short = (normalized[:47] + "...") if len(normalized) > 50 else normalized
    print(f"{orig_short:<50} {norm_short:<50}")

print("=" * 120)

# Build spell checking dictionary
print("📚 Building spell checking dictionary...")
all_valid_geographic_words = set()

if postal_codes_df is not None:
    for col in geographic_columns:
        if col in postal_codes_df.columns:
            for name_entry in postal_codes_df[col].dropna():
                normalized_names = improved_normalizer.normalize_single_address(name_entry)
                if normalized_names:
                    all_valid_geographic_words.update(normalized_names.split())

valid_words = list(all_valid_geographic_words)
print(f"✅ Geographic words: {len(valid_words)}")

# Word frequency counting
print("📊 Calculating word frequencies...")
BATCH_SIZE = 5000

def count_words_improved(address_batch):
    """Word counting with improved normalization"""
    word_counts = Counter()
    normalized_batch = normalize_batch_improved(address_batch, use_spell_check=False)
    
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
            executor.map(count_words_improved, address_batches),
            total=len(address_batches),
            desc="Word counting"
        ))
    
    for counter in batch_counters:
        train_word_counts.update(counter)
else:
    for batch in tqdm(address_batches, desc="Word counting"):
        batch_counter = count_words_improved(batch)
        train_word_counts.update(batch_counter)

print(f"📈 Unique words collected: {len(train_word_counts)}")
print(f"📈 Most common words: {train_word_counts.most_common(10)}")

# Create improved spell checker
spell_checker = TurkishSpellChecker(train_word_counts, valid_words)

# Process train data
print("🔄 Processing train data with improved normalization...")
train_batches = [train_data["address"].iloc[i:i+BATCH_SIZE].tolist() 
                for i in range(0, len(train_data), BATCH_SIZE)]

print(f"🚀 Training data normalization ({len(train_batches)} batches)...")

if NUM_CORES > 1:
    with ProcessPoolExecutor(max_workers=min(NUM_CORES//2, 6)) as executor:
        normalized_batches = list(tqdm(
            executor.map(partial(normalize_batch_improved, use_spell_check=False), train_batches),
            total=len(train_batches),
            desc="Train normalization"
        ))
    
    train_normalized = []
    for batch_result in normalized_batches:
        train_normalized.extend(batch_result)
else:
    train_normalized = []
    for batch in tqdm(train_batches, desc="Train normalization"):
        batch_result = normalize_batch_improved(batch, use_spell_check=False)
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
                executor.map(partial(normalize_batch_improved, use_spell_check=False), test_batches),
                total=len(test_batches),
                desc="Test normalization"
            ))
        
        test_normalized = []
        for batch_result in test_normalized_batches:
            test_normalized.extend(batch_result)
    else:
        test_normalized = []
        for batch in tqdm(test_batches, desc="Test normalization"):
            batch_result = normalize_batch_improved(batch, use_spell_check=False)
            test_normalized.extend(batch_result)
    
    test_data['normalized'] = test_normalized

# Save results
print("💾 Saving improved normalized data...")

train_output = pd.DataFrame({
    'address': train_data['address'],
    'normalized': train_data['normalized'],
    'label': train_data['label']
})
train_output.to_csv('train_normalized_improved.csv', index=False)
print("✓ Improved train data saved: train_normalized_improved.csv")

if test_data is not None:
    test_output = pd.DataFrame({
        'id': original_test_ids,
        'address': test_data['address'],
        'normalized': test_data['normalized']
    })
    test_output.to_csv('test_normalized_improved.csv', index=False)
    print("✓ Improved test data saved: test_normalized_improved.csv")

# Show comparison examples
print("\n📊 IMPROVED vs ORIGINAL COMPARISON:")
print("=" * 120)
print("Key Improvements:")
print("- Keeps 'daire', 'kat', 'mahalle', 'sokak' (not 'd', 'k', 'mah', 'sok')")
print("- Preserves 'no 15' instead of just '15'")
print("- Maintains semantic structure for better embeddings")
print("- Less aggressive filtering")
print("=" * 120)

for i in range(min(5, len(train_data))):
    original = train_data.iloc[i]['address']
    normalized = train_data.iloc[i]['normalized']
    print(f"Original:   {original}")
    print(f"Improved:   {normalized}")
    print("-" * 80)

print("\n🎉 PART 1 COMPLETE: IMPROVED NORMALIZATION")
print("=" * 80)
print("Generated Files:")
print("• train_normalized_improved.csv - Training data with SEMANTIC-PRESERVING normalization")
print("• test_normalized_improved.csv - Test data with SEMANTIC-PRESERVING normalization")
print("=" * 80)

gc.collect()