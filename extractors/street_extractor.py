import pandas as pd
import json
import re
from typing import Dict, List, Optional, Tuple, Set
from tqdm import tqdm
import numpy as np

tqdm.pandas()

class TurkishStreetExtractor:
    def __init__(self):
        """Initialize the street extractor for Turkish addresses."""
        # Street type indicators - these help identify street names
        self.street_types = {
            # Sokak
            'sokagi': 'sokak',
            'sokak': 'sokak',
            'sk': 'sokak',
            'sok': 'sokak',

            # Cadde
            'caddesi': 'cadde',
            'cadde': 'cadde',
            'cd': 'cadde',
            'cad': 'cadde',

            # Bulvar
            'bulvari': 'bulvar',
            'bulvar': 'bulvar',
            'blv': 'bulvar',
            'bul': 'bulvar',

            # Meydan
            'meydani': 'meydan',
            'meydan': 'meydan',
            'meyd': 'meydan',

            # Küme Evler
            'kume evleri': 'kume evler',
            'kume evler': 'kume evler',
            'kumevleri': 'kume evler',
            'kumevler': 'kume evler',

            # Yol
            'yolu': 'yol',
            'yol': 'yol',

            # Geçit
            'gecidi': 'gecit',
            'gecit': 'gecit',

            # Pasaj
            'pasaji': 'pasaj',
            'pasaj': 'pasaj',

            # Park
            'parki': 'park',
            'park': 'park',

            # Alan
            'alani': 'alan',
            'alan': 'alan',

            # Site
            'sitesi': 'site',
            'site': 'site',
        }
        
        # Words that should NOT be considered street names
        self.exclude_words = {
            # Administrative divisions
            'mahallesi', 'mahalle', 'mah', 'mh', 
            'koyu', 'koy', 'ky',
            'beldesi', 'belde', 'bel',
            'ilcesi', 'ilce', 'ilçe',
            'ili', 'il',
            
            # Building types
            'apartmani', 'apartman', 'apt', 
            'sitesi', 'site', 'blok', 'blk',
            'ishani', 'is merkezi', 'plaza', 
            'avm', 'alisveris merkezi',
            
            # Numeric/structural
            'kat', 'k', 'daire', 'd', 'numara', 'no', 'num',
            
            # Directional
            'ustu', 'alti', 'arkasi', 'onu', 'yani', 'karsisi', 'ici', 'disi', 'kapi',
            
            # Generic terms
            'merkez', 'center', 'orta', 'yeni', 'eski', 'buyuk', 'kucuk'
        }
        
        # Common street name prefixes that might help with validation
        self.common_street_prefixes = {
            'ataturk', 'fatih', 'sultan', 'cumhuriyet', 'istiklal', 'inonu', 
            'baris', 'zafer', 'istiklal', 'gazi', 'sehit', 'sahin', 'yildiz'
        }
        
    def _to_english_lowercase(self, text: str) -> str:
        """Convert Turkish text to English lowercase equivalent."""
        if not text:
            return ""
        
        # Turkish to English character mapping
        turkish_to_english = {
            'ç': 'c', 'ğ': 'g', 'ı': 'i', 'ö': 'o', 'ş': 's', 'ü': 'u',
            'Ç': 'c', 'Ğ': 'g', 'İ': 'i', 'Ö': 'o', 'Ş': 's', 'Ü': 'u',
            'â': 'a', 'î': 'i', 'û': 'u',
            'Â': 'a', 'Î': 'i', 'Û': 'u'
        }
        
        # Replace Turkish characters
        for turkish_char, english_char in turkish_to_english.items():
            text = text.replace(turkish_char, english_char)
        
        # Convert to lowercase
        return text.lower()
    
    def _clean_address(self, address: str) -> str:
        """Clean and normalize address text."""
        if not address:
            return ""
            
        # Convert to English lowercase
        address = self._to_english_lowercase(address)
        
        # Remove extra spaces and punctuation except for numbers
        address = re.sub(r'[^\w\s\d]', ' ', address)
        address = re.sub(r'\s+', ' ', address).strip()
        
        return address
    
    def extract_street(self, normalized_address: str) -> Tuple[Optional[str], Optional[str]]:
        """Extract street name and type from normalized address."""
        if not normalized_address:
            return None, None
        
        address = self._clean_address(normalized_address)
        words = address.split()
        
        # Look for street type indicators with better priority handling
        for i, word in enumerate(words):
            if word in self.street_types:
                street_type = self.street_types[word]
                
                # Try different patterns for street name extraction
                patterns_to_try = [
                    # Pattern 1: Words immediately before the street type
                    (max(0, i-2), i),  # Look back 2 words
                    # Pattern 2: Single word before street type
                    (i-1, i) if i > 0 else (0, 0),
                    # Pattern 3: Handle cases with numeric street names
                    (i-1, i) if i > 0 and words[i-1].isdigit() else (0, 0)
                ]
                
                for start, end in patterns_to_try:
                    if start >= end:
                        continue
                        
                    street_name_candidate = " ".join(words[start:end])
                    
                    # Additional validation: check if candidate contains exclude words
                    candidate_words = street_name_candidate.split()
                    if any(w in self.exclude_words for w in candidate_words):
                        continue
                        
                    if self._is_valid_street_name(street_name_candidate):
                        return street_name_candidate, street_type
        
        # Additional fallback patterns for Turkish addresses
        turkish_street_patterns = [
            r'(\w+\s+\w+)\s+(sokagi|sokak|sk|sok|caddesi|cadde|cd|cad)',
            r'(\w+)\s+(sokagi|sokak|sk|sok|caddesi|cadde|cd|cad)',
            r'(\d+)\s+(sokak|sk|sok|cadde|cd|cad)'
        ]
        
        for pattern in turkish_street_patterns:
            match = re.search(pattern, address)
            if match:
                street_name = match.group(1)
                street_type_word = match.group(2)
                street_type = self.street_types.get(street_type_word, 'sokak')
                
                if self._is_valid_street_name(street_name):
                    return street_name, street_type
        
        return None, None
        
        # If no street type found, try to identify numeric streets
        for i, word in enumerate(words):
            if word.isdigit() and i < len(words) - 1:
                next_word = words[i+1]
                # Check if next word might be a street type abbreviation
                if next_word in ['sk', 'sok', 'cad', 'cd', 'bul', 'blv']:
                    street_name_candidate = word
                    street_type = self.street_types.get(next_word, 'sokak')
                    if self._is_valid_street_name(street_name_candidate):
                        return street_name_candidate, street_type
        
        return None, None
    
    def _is_valid_street_name(self, candidate: str) -> bool:
        """Validate if a candidate string is likely a street name."""
        if not candidate:
            return False
        
        # Check if it's in exclude list
        if candidate in self.exclude_words:
            return False
        
        # Check if it's too short (but allow numeric street names)
        if len(candidate) < 2 and not candidate.isdigit():
            return False
        
        # Check if it's a single common prefix (like "ataturk")
        if candidate in self.common_street_prefixes:
            return True
        
        # For numeric street names, validate the number range
        if candidate.isdigit():
            num = int(candidate)
            # Most street numbers are between 1 and 10000
            if num < 1 or num > 100000:
                return False
        
        # Check if it contains any exclude words
        candidate_words = candidate.split()
        for word in candidate_words:
            if word in self.exclude_words:
                return False
        
        return True
    
    def process_addresses(self, input_file: str, address_column: str = 'address',
                         normalized_column: str = 'normalized_address',
                         output_file: str = 'addresses_with_streets.csv') -> pd.DataFrame:
        """Process addresses from CSV file to extract street information."""
        try:
            # Read the input CSV
            df = pd.read_csv(input_file, encoding='utf-8')
            print(f"Loaded {len(df)} addresses from {input_file}")
            
            # Check if required columns exist
            if normalized_column not in df.columns:
                print(f"Error: Required normalized address column '{normalized_column}' not found")
                print(f"Available columns: {list(df.columns)}")
                raise ValueError(f"Missing required column: {normalized_column}")
            
            print("Extracting streets...")
            
            df[normalized_column] = df[normalized_column].fillna("").astype(str)
            
            df['extracted_street'] = df[normalized_column].progress_apply(self.extract_street)
            
            # Extract streets
            street_names = []
            street_types = []
            
            for _, row in tqdm(df.iterrows(), total=len(df), desc="Processing"):
                street_name, street_type = self.extract_street(row[normalized_column])
                street_names.append(street_name)
                street_types.append(street_type)
            
            # Add results to dataframe
            df['extracted_street'] = street_names
            df['street_type'] = street_types
            
            # Statistics
            total_addresses = len(df)
            street_extracted_count = df['extracted_street'].notna().sum()
            
            print(f"\nProcessing Results:")
            print(f"Total addresses: {total_addresses}")
            print(f"Streets extracted: {street_extracted_count}")
            print(f"Street extraction rate: {street_extracted_count/total_addresses*100:.1f}%")
            
            # Show street types distribution
            if street_extracted_count > 0:
                type_dist = df['street_type'].value_counts()
                print(f"\nStreet types distribution:")
                for stype, count in type_dist.items():
                    print(f"  {stype}: {count}")
            
            # Save results
            df.to_csv(output_file, index=False, encoding='utf-8')
            print(f"\nResults saved to {output_file}")
            
            return df
            
        except Exception as e:
            print(f"Error processing addresses: {e}")
            raise


def main():
    """Main function to run the street extraction tool."""
    # Initialize the extractor
    extractor = TurkishStreetExtractor()
    
    # Example usage
    input_file = "train_addresses_with_neighborhoods.csv"  # Input file with addresses
    
    try:
        # Process addresses
        results_df = extractor.process_addresses(
            input_file,
            normalized_column='normalized_address',
            output_file='train_addresses_with_streets.csv'
        )
        
        # Display sample results
        print("\nSample Results:")
        print("=" * 80)
        sample_size = min(10, len(results_df))
        sample_df = results_df.head(sample_size)
        
        for i, row in sample_df.iterrows():
            print(f"\nOriginal: {row.get('address', 'N/A')[:60]}...")
            print(f"Normalized: {row.get('normalized_address', 'N/A')[:60]}...")
            print(f"Street: {row.get('extracted_street', 'Not found')}")
            print(f"Street Type: {row.get('street_type', 'N/A')}")
            print("-" * 40)
        
        # Show statistics
        street_extracted = results_df['extracted_street'].notna().sum()
        print(f"\nExtraction Statistics:")
        print(f"Total addresses processed: {len(results_df)}")
        print(f"Streets successfully extracted: {street_extracted}")
        print(f"Success rate: {street_extracted/len(results_df)*100:.1f}%")
        
        # Show most common street types
        if street_extracted > 0:
            print(f"\nMost common street types:")
            type_counts = results_df['street_type'].value_counts().head(5)
            for stype, count in type_counts.items():
                print(f"  {stype}: {count}")
                
        # Show some examples of extracted streets
        if street_extracted > 0:
            print(f"\nSample extracted streets:")
            street_examples = results_df[results_df['extracted_street'].notna()].head(5)
            for i, row in street_examples.iterrows():
                print(f"  {row['extracted_street']} ({row.get('street_type', 'unknown')})")
            
    except Exception as e:
        print(f"Error in main execution: {e}")


if __name__ == "__main__":
    main()