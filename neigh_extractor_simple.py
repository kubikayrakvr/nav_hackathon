import pandas as pd
import json
import re
from typing import Dict, List, Optional, Tuple, Set
from tqdm import tqdm
import numpy as np

tqdm.pandas()

class TurkishNeighborhoodExtractor:
    def __init__(self):
        """Initialize the neighborhood extractor for Turkish addresses."""
        # Neighborhood type indicators - these help identify neighborhood names
        self.neighborhood_types = {
            # Mahalle
            'mahallesi': 'mahalle',
            'mahalle': 'mahalle',
            'mah': 'mahalle',
            'mh': 'mahalle',
            
            # Köy
            'koyu': 'koy',
            'koy': 'koy',
            'ky': 'koy',
            
            # Belde
            'beldesi': 'belde',
            'belde': 'belde',
            'bel': 'belde',
            
            # Semt (district/area)
            'semti': 'semt',
            'semt': 'semt',
            
            # Bucak
            'bucagi': 'bucak',
            'bucak': 'bucak',
            
            # Kasaba
            'kasabasi': 'kasaba',
            'kasaba': 'kasaba',

            'koyu': 'koy',
            'koy': 'koy',

            'beldesi': 'belde',
            'belde': 'belde',

            'mezrasi': 'mezra',
            'mezra': 'mezra',

            'mevkii': 'mevki',
            'mevki': 'mevki'
        }
        
        # Words that should NOT be considered neighborhood names
        self.exclude_words = {
            # Street types
            'sokagi', 'sokak', 'sk', 'sok',
            'caddesi', 'cadde', 'cd', 'cad',
            'bulvari', 'bulvar', 'blv', 'bul',
            'meydani', 'meydan', 'meyd',
            'yolu', 'yol', 'gecidi', 'gecit',
            'pasaji', 'pasaj', 'parki', 'park',
            'alani', 'alan', 'sitesi', 'site',
            
            # Administrative divisions (higher level)
            'ilcesi', 'ilce', 'ilçe', 'ili', 'il',
            
            # Building types
            'apartmani', 'apartman', 'apt', 
            'blok', 'blk', 'ishani', 'is', 'merkezi',
            'plaza', 'avm', 'alisveris',
            
            # Numeric/structural
            'kat', 'k', 'daire', 'd', 'numara', 'no', 'num',
            
            # Directional
            'ustu', 'alti', 'arkasi', 'onu', 'yani', 'karsisi', 
            'ici', 'disi', 'kapi', 'sol', 'sag', 'orta',
            
            # Generic terms
            'merkez', 'center', 'yeni', 'eski', 'buyuk', 'kucuk',
            
            # Common non-neighborhood words
            'evleri', 'evler', 'kumevleri', 'kumevler', 'kume',
            'tesisleri', 'tesisler', 'organize', 'sanayi',
            'bolgesi', 'bolge', 'kampusu', 'kampus'
        }
        
        # Common neighborhood name patterns
        self.common_neighborhood_patterns = {
            # Religious/historical names
            'fatih', 'sultan', 'cami', 'camii', 'mosque',
            'imam', 'hoca', 'efendi', 'bey', 'pasha', 'pasa',
            
            # Geographic features
            'tepe', 'dag', 'ova', 'vadi', 'dere', 'su', 'gol',
            'deniz', 'sahil', 'koy', 'ada', 'burun',
            
            # Historical/cultural
            'eski', 'yeni', 'orta', 'asagi', 'yukari',
            'dogu', 'bati', 'kuzey', 'guney',
            'birinci', '1', 'ikinci', '2', 'ucuncu', '3',
            
            # Common Turkish names
            'ahmet', 'mehmet', 'mustafa', 'ali', 'hasan',
            'huseyin', 'ibrahim', 'ismail', 'osman', 'omer'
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
    
    def extract_neighborhood(self, normalized_address: str) -> Tuple[Optional[str], Optional[str]]:
        """Extract neighborhood name and type from normalized address."""
        if not normalized_address:
            return None, None
        
        address = self._clean_address(normalized_address)
        words = address.split()
        
        # Look for neighborhood type indicators
        for i, word in enumerate(words):
            if word in self.neighborhood_types:
                neighborhood_type = self.neighborhood_types[word]
                
                # Try different patterns for neighborhood name extraction
                patterns_to_try = [
                    # Pattern 1: Multiple words before the neighborhood type
                    (max(0, i-3), i),  # Look back 3 words
                    (max(0, i-2), i),  # Look back 2 words
                    # Pattern 2: Single word before neighborhood type
                    (i-1, i) if i > 0 else (0, 0),
                ]
                
                for start, end in patterns_to_try:
                    if start >= end:
                        continue
                        
                    neighborhood_name_candidate = " ".join(words[start:end])
                    
                    # Skip if candidate is too short
                    if len(neighborhood_name_candidate.strip()) < 2:
                        continue
                    
                    # Additional validation: check if candidate contains exclude words
                    candidate_words = neighborhood_name_candidate.split()
                    if any(w in self.exclude_words for w in candidate_words):
                        continue
                        
                    if self._is_valid_neighborhood_name(neighborhood_name_candidate):
                        return neighborhood_name_candidate.strip(), neighborhood_type
        
        # Additional fallback patterns for Turkish neighborhoods
        turkish_neighborhood_patterns = [
            # Pattern: Name + Mahalle types
            r'(\w+(?:\s+\w+)*)\s+(mahallesi|mahalle|mah|mh)',
            
            # Pattern: Name + Köy types
            r'(\w+(?:\s+\w+)*)\s+(koyu|koy|ky)',
            
            # Pattern: Name + Belde types
            r'(\w+(?:\s+\w+)*)\s+(beldesi|belde|bel)',
            
            # Pattern: Name + Semt types
            r'(\w+(?:\s+\w+)*)\s+(semti|semt)',
            
            # Pattern: Name + Bucak types
            r'(\w+(?:\s+\w+)*)\s+(bucagi|bucak)',
            
            # Pattern: Name + Kasaba types
            r'(\w+(?:\s+\w+)*)\s+(kasabasi|kasaba)',
            
            # Pattern: Name + Mezra types
            r'(\w+(?:\s+\w+)*)\s+(mezrasi|mezra)',
            
            # Pattern: Name + Mevki types
            r'(\w+(?:\s+\w+)*)\s+(mevkii|mevki)'
        ]
        
        for pattern in turkish_neighborhood_patterns:
            matches = re.finditer(pattern, address)
            for match in matches:
                neighborhood_name = match.group(1).strip()
                neighborhood_type_word = match.group(2)
                neighborhood_type = self.neighborhood_types.get(neighborhood_type_word, 'mahalle')
                
                if self._is_valid_neighborhood_name(neighborhood_name):
                    return neighborhood_name, neighborhood_type
        
        # Try to find neighborhoods without explicit type indicators
        # Look for common neighborhood naming patterns
        for i, word in enumerate(words):
            if word in self.common_neighborhood_patterns:
                # Check if this could be part of a neighborhood name
                potential_start = max(0, i-1)
                potential_end = min(len(words), i+3)
                
                for start in range(potential_start, i+1):
                    for end in range(i+1, potential_end+1):
                        if end > start:
                            candidate = " ".join(words[start:end])
                            if self._is_valid_neighborhood_name(candidate) and len(candidate) > 3:
                                # Default to mahalle if no specific type found
                                return candidate.strip(), 'mahalle'
        
        return None, None
    
    def _is_valid_neighborhood_name(self, candidate: str) -> bool:
        """Validate if a candidate string is likely a neighborhood name."""
        if not candidate:
            return False
        
        candidate = candidate.strip()
        
        # Check if it's too short
        if len(candidate) < 2:
            return False
        
        # Check if it's too long (most neighborhood names are under 30 characters)
        if len(candidate) > 50:
            return False
        
        # Check if it's purely numeric (unlikely to be a neighborhood name)
        if candidate.isdigit():
            return False
        
        # Check if it contains any exclude words
        candidate_words = candidate.split()
        for word in candidate_words:
            if word in self.exclude_words:
                return False
        
        # Check for valid Turkish neighborhood name patterns
        # Should contain at least one letter
        if not re.search(r'[a-zA-Z]', candidate):
            return False
        
        # Exclude single letters or very short abbreviations
        if len(candidate) < 3 and not any(word in self.common_neighborhood_patterns for word in candidate_words):
            return False
        
        # Additional validation: common neighborhood name patterns
        has_common_pattern = any(pattern in candidate for pattern in self.common_neighborhood_patterns)
        
        # If it has a common pattern or is a reasonable length, consider it valid
        if has_common_pattern or len(candidate) >= 4:
            return True
        
        return False
    
    def process_addresses(self, input_file: str, address_column: str = 'address',
                         normalized_column: str = 'normalized_address',
                         output_file: str = 'train_addresses_with_neighborhoods.csv') -> pd.DataFrame:
        """Process addresses from CSV file to extract neighborhood information."""
        try:
            # Read the input CSV
            df = pd.read_csv(input_file, encoding='utf-8')
            print(f"Loaded {len(df)} addresses from {input_file}")
            
            # Check if required columns exist
            required_columns = [address_column]
            if normalized_column != address_column and normalized_column in df.columns:
                required_columns.append(normalized_column)
            elif normalized_column != address_column:
                print(f"Warning: Normalized address column '{normalized_column}' not found")
                print(f"Using original address column '{address_column}' instead")
                normalized_column = address_column
            
            for col in required_columns:
                if col not in df.columns:
                    print(f"Error: Required column '{col}' not found")
                    print(f"Available columns: {list(df.columns)}")
                    raise ValueError(f"Missing required column: {col}")
            
            print("Extracting neighborhoods...")
            
            # Ensure the address column is string type
            df[normalized_column] = df[normalized_column].fillna("").astype(str)
            
            # Extract neighborhoods
            neighborhood_names = []
            neighborhood_types = []
            
            for _, row in tqdm(df.iterrows(), total=len(df), desc="Processing"):
                neighborhood_name, neighborhood_type = self.extract_neighborhood(row[normalized_column])
                neighborhood_names.append(neighborhood_name)
                neighborhood_types.append(neighborhood_type)
            
            # Add results to dataframe
            df['extracted_neighborhood'] = neighborhood_names
            df['neighborhood_type'] = neighborhood_types
            
            # Statistics
            total_addresses = len(df)
            neighborhood_extracted_count = df['extracted_neighborhood'].notna().sum()
            
            print(f"\nProcessing Results:")
            print(f"Total addresses: {total_addresses}")
            print(f"Neighborhoods extracted: {neighborhood_extracted_count}")
            print(f"Neighborhood extraction rate: {neighborhood_extracted_count/total_addresses*100:.1f}%")
            
            # Show neighborhood types distribution
            if neighborhood_extracted_count > 0:
                type_dist = df['neighborhood_type'].value_counts()
                print(f"\nNeighborhood types distribution:")
                for ntype, count in type_dist.items():
                    print(f"  {ntype}: {count}")
            
            # Show most common neighborhoods
            if neighborhood_extracted_count > 0:
                print(f"\nMost common neighborhoods:")
                neighborhood_dist = df['extracted_neighborhood'].value_counts().head(10)
                for neighborhood, count in neighborhood_dist.items():
                    print(f"  {neighborhood}: {count}")
            
            # Save results
            df.to_csv(output_file, index=False, encoding='utf-8')
            print(f"\nResults saved to {output_file}")
            
            return df
            
        except Exception as e:
            print(f"Error processing addresses: {e}")
            raise


def main():
    """Main function to run the neighborhood extraction tool."""
    # Initialize the extractor
    extractor = TurkishNeighborhoodExtractor()
    
    # Example usage
    input_file = "test_addresses_with_districts.csv"  # Input file with addresses - adjust this to your actual file name
    
    try:
        # Process addresses
        results_df = extractor.process_addresses(
            input_file,
            address_column='address',  # Adjust column name as needed
            normalized_column='normalized_address',  # Will fallback to 'address' if not found
            output_file='test_addresses_with_neighborhoods.csv'
        )
        
        # Display sample results
        print("\nSample Results:")
        print("=" * 80)
        sample_size = min(10, len(results_df))
        sample_df = results_df.head(sample_size)
        
        for i, row in sample_df.iterrows():
            print(f"\nOriginal: {row.get('address', 'N/A')[:60]}...")
            if 'normalized_address' in row and row.get('normalized_address') != row.get('address'):
                print(f"Normalized: {row.get('normalized_address', 'N/A')[:60]}...")
            print(f"Neighborhood: {row.get('extracted_neighborhood', 'Not found')}")
            print(f"Neighborhood Type: {row.get('neighborhood_type', 'N/A')}")
            print("-" * 40)
        
        # Show statistics
        neighborhood_extracted = results_df['extracted_neighborhood'].notna().sum()
        print(f"\nExtraction Statistics:")
        print(f"Total addresses processed: {len(results_df)}")
        print(f"Neighborhoods successfully extracted: {neighborhood_extracted}")
        print(f"Success rate: {neighborhood_extracted/len(results_df)*100:.1f}%")
        
        # Show most common neighborhood types
        if neighborhood_extracted > 0:
            print(f"\nMost common neighborhood types:")
            type_counts = results_df['neighborhood_type'].value_counts()
            for ntype, count in type_counts.items():
                print(f"  {ntype}: {count}")
                
        # Show some examples of extracted neighborhoods
        if neighborhood_extracted > 0:
            print(f"\nSample extracted neighborhoods:")
            neighborhood_examples = results_df[results_df['extracted_neighborhood'].notna()].head(10)
            for i, row in neighborhood_examples.iterrows():
                print(f"  {row['extracted_neighborhood']} ({row.get('neighborhood_type', 'unknown')})")
            
    except FileNotFoundError:
        print(f"Error: Input file '{input_file}' not found.")
        print("Please make sure the file exists and update the 'input_file' variable with the correct filename.")
    except Exception as e:
        print(f"Error in main execution: {e}")


if __name__ == "__main__":
    main()