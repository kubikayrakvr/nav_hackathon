import pandas as pd
import json
import re
from typing import Dict, List, Optional
from tqdm import tqdm

tqdm.pandas()

class TurkishAddressNormalizer:
    def __init__(self):
        """Initialize the address normalizer."""
        pass
        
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
    
    def _separate_numeric_letters(self, text: str) -> str:
        """Separate numeric and letter expressions (e.g., '4eylul' -> '4 eylul')."""
        # Pattern to find digit followed by letter or letter followed by digit
        # This will handle cases like: 4eylul, eylul4, 123abc, abc123
        
        # Insert space between digit and letter
        text = re.sub(r'(\d)([a-z])', r'\1 \2', text)
        
        # Insert space between letter and digit
        text = re.sub(r'([a-z])(\d)', r'\1 \2', text)
        
        return text
    
    def normalize_address(self, address: str) -> str:
        """Normalize address text to English lowercase with separated numeric/letter expressions."""
        if pd.isna(address) or not address:
            return ""
        
        # Convert to string and strip whitespace
        address = str(address).strip()
        
        # Convert to English lowercase
        address = self._to_english_lowercase(address)
        
        # Replace multiple spaces with single space
        address = re.sub(r'\s+', ' ', address)
        
        # Replace all punctuation with space (keep alphanumeric and spaces only)
        address = re.sub(r'[^\w\s]', ' ', address)
        
        # Separate numeric and letter expressions
        address = self._separate_numeric_letters(address)
        
        # English lowercase address replacements
        address_replacements = {
            # ===== CORE STREET TYPES (Expanded) =====
            # --- Neighborhood / Street / Avenue / Boulevard ---
            r'\bmah\b\.?': 'mahallesi',
            r'\bmh\b\.?': 'mahallesi',
            r'\bmhle\b': 'mahallesi',
            r'\bmahalle\b': 'mahallesi',
            r'\bmahallesi\b': 'mahallesi', # Standardize the full form itself

            r'\bsok\b\.?': 'sokak',
            r'\bsk\b\.?': 'sokak',
            r'\bsoka\b': 'sokak', # Common typo (missing 'k')
            r'\bsokk\b': 'sokak', # Common typo (double 'k')
            r'\bsokagi\b': 'sokak', # Sometimes written with suffix already
            r'\bsokak\b': 'sokak', # Standardize the full form

            r'\bcad\b\.?': 'caddesi',
            r'\bcd\b\.?': 'caddesi',
            r'\bcadde\b': 'caddesi',
            r'\bcdd\b': 'caddesi', # Common typo (double 'd')
            r'\bcaddesi\b': 'caddesi', # Standardize the full form

            r'\bbul\b\.?': 'bulvari',
            r'\bblv\b\.?': 'bulvari',
            r'\bblvr\b': 'bulvari',
            r'\bbulvar\b': 'bulvari',
            r'\bbulvari\b': 'bulvari', # Standardize the full form

            # --- New: Less Common Road Types ---
            r'\byol\b': 'yolu',
            r'\bylu\b': 'yolu', # Rare but possible abbreviation
            r'\bpark\b': 'parki',
            r'\bgec\b': 'gecidi', # Geçidi (Passage)
            r'\bgecit\b': 'gecidi', # Common misspelling of 'geçit'
            r'\bgecidi\b': 'gecidi',

            # ===== BUILDING AND PROPERTY TYPES (Expanded) =====
            # --- Apartment / Site / Block ---
            r'\bapt\b\.?': 'apartmani',
            r'\bap\b\.?': 'apartmani',
            r'\bapart\b': 'apartmani',
            r'\bapartmani\b': 'apartmani',

            r'\bsit\b\.?': 'sitesi',
            r'\bsite\b': 'sitesi',
            r'\bsitesi\b': 'sitesi',

            r'\bblok\b\.?': 'blok',
            r'\bbl\b\.?': 'blok',
            r'\bblk\b': 'blok',

            # --- New: Housing & Development ---
            r'\bkonut\b': 'konutlari',
            r'\bevler\b': 'evleri',
            r'\blojman\b': 'lojmani',
            r'\bresidance\b': 'rezidans', # Common English intrusion
            r'\brezidans\b': 'rezidans',
            r'\bplaza\b': 'plaza',
            r'\bkule\b': 'kulesi',
            r'\bishani\b': 'ishani',
            r'\bcenter\b': 'merkezi', # English

            # ===== LOCATION AND PLACE TYPES (Expanded) =====
            # --- Village / Location / Dead end ---
            r'\bkoy\b': 'koyu',
            r'\bkoyu\b': 'koyu',

            r'\bmevk\b': 'mevkii',
            r'\bmevki\b': 'mevkii',
            r'\bmevkii\b': 'mevkii',

            r'\bckmz\b': 'cikmazi',
            r'\bcikmaz\b': 'cikmazi',
            r'\bcikmazi\b': 'cikmazi',

            # --- New: Geographical Features ---
            r'\bov\b': 'ovasi', # Ovası (Plain)
            r'\bova\b': 'ovasi',
            r'\bdere\b': 'deresi',
            r'\bdr\b(?!\w)': 'daire',
            r'\btepe\b': 'tepesi',
            r'\bcd\b(?!\w)': 'caddesi', # Ensure this doesn't catch part of a word

            # ===== INSTITUTIONS (Expanded) =====
            # --- Education ---
            r'\buniv\b': 'universitesi',
            r'\buni\b': 'universitesi',
            r'\büniversite\b': 'universitesi', # Handle ü
            r'\bfak\b': 'fakultesi',
            r'\bfakulte\b': 'fakultesi',

            r'\bokul\b': 'okulu',
            r'\bilkok\b': 'ilkokulu',
            r'\blise\b': 'lisesi',
            r'\banadolu lise\b': 'anadolu lisesi', # Handle compound term
            r'\banaok\b': 'anaokulu',
            r'\bkres\b': 'kresi',
            r'\byuksekokul\b': 'yuksekokulu',

            # --- Health ---
            r'\bhast\b': 'hastanesi',
            r'\bhst\b': 'hastanesi',
            r'\bsaglik ocagi\b': 'saglik ocagi',
            r'\bsag\b': 'saglik',
            r'\bmed\b': 'medikal', # From "Medical Center"
            r'\bpoliklinik\b': 'poliklinigi',

            # --- Municipal & Government ---
            r'\bbeled\b': 'belediyesi',
            r'\bbel\b': 'belediyesi',
            r'\bbelediyesi\b': 'belediyesi',

            r'\bmud\b': 'mudurlugu',
            r'\bmd\b': 'mudurlugu',
            r'\bmudurluk\b': 'mudurlugu', # Common informal usage
            r'\bmdr\b': 'mudurlugu',

            r'\bkaym\b': 'kaymakamligi',
            r'\bvalil\b': 'valiligi',

            r'\bkarakol\b': 'karakolu',
            r'\bpolis mer\b': 'polis merkezi',

            # --- Religious ---
            r'\bcami\b': 'camii',
            r'\bcamii\b': 'camii',
            r'\bmescid\b': 'mescidi',

            # ===== COMMERCIAL & INDUSTRIAL (Expanded) =====
            r'\bsan\b': 'sanayi',
            r'\bsnay\b': 'sanayi',
            r'\bsanayi\b': 'sanayi',

            r'\bosb\b': 'osb',
            r'\borg\b': 'organize',
            r'\btic\b': 'ticaret',
            r'\bmer\b': 'merkezi',
            r'\biskur\b': 'ismeri', # İş Merkezi

            # ===== DIRECTIONAL AND RELATIONAL TERMS =====
            # Crucial for parsing relative addresses
            r'\bust\b': 'ustu',
            r'\büstü\b': 'ustu',
            r'\balt\b': 'alti',
            r'\balti\b': 'alti',
            r'\barka\b': 'arkasi',
            r'\barkasi\b': 'arkasi',
            r'\bon\b': 'onu',
            r'\bonu\b': 'onu',
            r'\byan\b': 'yani',
            r'\byani\b': 'yani',
            r'\bkarsi\b': 'karsisi',
            r'\bkrsisi\b': 'karsisi',
            r'\bkarsisi\b': 'karsisi',
            r'\bic\b': 'ici', # İçi (inside)
            r'\bici\b': 'ici',
            r'\bdis\b': 'disi', # Dışı (outside)
            r'\bkapisi\b': 'kapi', # Kapı (Gate/Entrance)

            # ===== NUMERIC AND ORDINAL TERMS =====
            r'\bno\b\.?': 'numara',
            r'\bnr\b\.?': 'numara',
            r'\bnum\b\.?': 'numara',
            r'\bnumara\b': 'numara',

            r'\bkat\b\.?': 'kat',
            r'\bkt\b\.?': 'kat',

            r'\bdair\b': 'daire', # Common truncation
            r'\bdr\b(?!eri)': 'daire',

            # ===== GENERAL AND LANDMARK TERMS =====
            r'\bev\b': 'evi',
            r'\bis\b': 'ishani',
            r'\bish\b': 'ishani',
            r'\bpazar\b': 'pazari',
            r'\bmarkt\b': 'market',
            r'\bbakkl\b': 'bakkal',
            r'\bmanav\b': 'manav',
            r'\bkuyum\b': 'kuyumcu',

            r'\bhast\b': 'hastanesi',
            r'\bhst\b': 'hastanesi',
        }

        for pattern, replacement in address_replacements.items():
            address = re.sub(pattern, replacement, address)
        
        # Clean up extra spaces after all transformations
        address = re.sub(r'\s+', ' ', address).strip()
        
        return address
    
    def process_addresses(self, input_file: str, address_column: str = 'address') -> pd.DataFrame:
        """Process addresses from CSV file."""
        try:
            # Read the input CSV
            df = pd.read_csv(input_file, encoding='utf-8')
            print(f"Loaded {len(df)} addresses from {input_file}")
            
            # Check if address column exists
            if address_column not in df.columns:
                print(f"Warning: Column '{address_column}' not found. Available columns: {list(df.columns)}")
                # Try to find address-like column
                possible_cols = [col for col in df.columns if 'address' in col.lower() or 'adres' in col.lower()]
                if possible_cols:
                    address_column = possible_cols[0]
                    print(f"Using column '{address_column}' instead")
                else:
                    raise ValueError("No address column found")
            
            print("Normalizing addresses...")
            df['normalized_address'] = df[address_column].progress_apply(self.normalize_address)
            
            # Add statistics
            total_addresses = len(df)
            normalized_count = df['normalized_address'].notna().sum()
            
            print(f"\nNormalization Results:")
            print(f"Total addresses: {total_addresses}")
            print(f"Successfully normalized: {normalized_count}")
            print(f"Normalization rate: {normalized_count/total_addresses*100:.1f}%")
            
            return df
            
        except Exception as e:
            print(f"Error processing addresses: {e}")
            raise
    
    def save_results(self, df: pd.DataFrame, output_prefix: str = "normalized_addresses"):
        """Save results to CSV and JSON files."""
        try:
            # Save to CSV
            csv_filename = f"{output_prefix}.csv"
            df.to_csv(csv_filename, index=False, encoding='utf-8')
            print(f"Results saved to {csv_filename}")
            
            # Prepare data for JSON (handle NaN values)
            json_data = []
            for _, row in df.iterrows():
                record = {}
                for col in df.columns:
                    value = row[col]
                    if pd.isna(value):
                        record[col] = None
                    else:
                        record[col] = str(value) if not isinstance(value, (int, float, bool)) else value
                json_data.append(record)
            
            # Save to JSON
            json_filename = f"{output_prefix}.json"
            with open(json_filename, 'w', encoding='utf-8') as f:
                json.dump(json_data, f, ensure_ascii=False, indent=2)
            print(f"Results saved to {json_filename}")
            
            # Create summary statistics
            summary = {
                "normalization_summary": {
                    "total_addresses": len(df),
                    "normalized_addresses": df['normalized_address'].notna().sum(),
                    "normalization_rate": f"{df['normalized_address'].notna().sum()/len(df)*100:.1f}%"
                }
            }
            
            summary_filename = f"{output_prefix}_summary.json"
            with open(summary_filename, 'w', encoding='utf-8') as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)
            print(f"Summary saved to {summary_filename}")
            
        except Exception as e:
            print(f"Error saving results: {e}")
            raise


def main():
    """Main function to run the address normalization tool."""
    # Initialize the normalizer
    normalizer = TurkishAddressNormalizer()
    
    # Example usage
    input_file = "preexisting_data/test.csv"  # Change this to your input file
    
    try:
        # Process addresses
        results_df = normalizer.process_addresses(input_file, address_column='address')
        
        # Save results
        normalizer.save_results(results_df, "test_normalized_addresses")
        
        # Display sample results
        print("\nSample Normalization Results:")
        print("="*80)
        sample_size = min(10, len(results_df))
        for i in range(sample_size):
            row = results_df.iloc[i]
            print(f"\nOriginal: {row.get('address', 'N/A')}")
            print(f"Normalized: {row.get('normalized_address', 'N/A')}")
        
    except Exception as e:
        print(f"Error in main execution: {e}")


if __name__ == "__main__":
    main()