import pandas as pd
import json
import re
from typing import Dict, List, Optional
from tqdm import tqdm

tqdm.pandas()

class TurkishCityExtractor:
    def __init__(self, cities_file_path: str = "address_dataset/iller.csv"):
        """Initialize the city extractor with Turkish cities data (English lowercase only)."""
        self.cities_df = None
        self.cities_list = []
        self.cities_variations = {}
        self.load_cities_data(cities_file_path)
        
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
    
    def load_cities_data(self, file_path: str):
        """Load Turkish cities data from CSV file and convert to English lowercase."""
        try:
            self.cities_df = pd.read_csv(file_path, encoding='utf-8')
            if 'ilAdi' in self.cities_df.columns:
                # Convert to English lowercase
                self.cities_list = [self._to_english_lowercase(city) 
                                   for city in self.cities_df['ilAdi'].tolist()]
                self._create_city_variations()
                print(f"Loaded {len(self.cities_list)} cities from {file_path}")
            else:
                print(f"Warning: 'ilAdi' column not found in {file_path}")
                self._use_fallback_cities()
        except FileNotFoundError:
            print(f"Cities file not found: {file_path}")
            print("Using fallback city list...")
            self._use_fallback_cities()
        except Exception as e:
            print(f"Error loading cities data: {e}")
            self._use_fallback_cities()
    
    def _use_fallback_cities(self):
        """Use a fallback list of major Turkish cities in English lowercase."""
        fallback_cities = [
            'adana', 'adiyaman', 'afyonkarahisar', 'agri', 'amasya', 'ankara', 'antalya', 
            'artvin', 'aydin', 'balikesir', 'bilecik', 'bingol', 'bitlis', 'bolu', 
            'burdur', 'bursa', 'canakkale', 'cankiri', 'corum', 'denizli', 'diyarbakir', 
            'edirne', 'elazig', 'erzincan', 'erzurum', 'eskisehir', 'gaziantep', 'giresun', 
            'gumushane', 'hakkari', 'hatay', 'isparta', 'mersin', 'istanbul', 'izmir', 
            'kars', 'kastamonu', 'kayseri', 'kirklareli', 'kirsehir', 'kocaeli', 'konya', 
            'kutahya', 'malatya', 'manisa', 'kahramanmaras', 'mardin', 'mugla', 'mus', 
            'nevsehir', 'nigde', 'ordu', 'rize', 'sakarya', 'samsun', 'siirt', 'sinop', 
            'sivas', 'tekirdag', 'tokat', 'trabzon', 'tunceli', 'sanliurfa', 'usak', 
            'van', 'yozgat', 'zonguldak', 'aksaray', 'bayburt', 'karaman', 'kirikkale', 
            'batman', 'sirnak', 'bartin', 'ardahan', 'igdir', 'yalova', 'karabuk', 'kilis', 
            'osmaniye', 'duzce'
        ]
        self.cities_list = fallback_cities
        self._create_city_variations()
        print(f"Using fallback cities list with {len(self.cities_list)} cities")
    
    def _create_city_variations(self):
        """Create variations of city names in English lowercase."""
        self.cities_variations = {}
        
        city_abbreviations = {
            "adana": ["adn", "adana"],
            "adiyaman": ["adiyamn", "adym", "adiyaman"],
            "afyonkarahisar": ["afyon", "afyonkarahisr", "afyonkarahisar"],
            "agri": ["agri"],
            "amasya": ["amsya", "amasy", "amasya"],
            "ankara": ["ankra", "ankar", "ankara"],
            "antalya": ["antlya", "antaly", "antalya"],
            "artvin": ["artin", "arvin", "artvin"],
            "aydin": ["aydn", "aydin"],
            "balikesir": ["balikesr", "balik", "balikesir"],
            "bilecik": ["blecik", "bilecik"],
            "bingol": ["bingl", "bingol"],
            "bitlis": ["btlis", "bitlis"],
            "bolu": ["bolu"],
            "burdur": ["brdur", "burdur"],
            "bursa": ["brsa", "bursa"],
            "canakkale": ["cankkale", "canakl", "canakkale"],
            "cankiri": ["cankri", "cankiri"],
            "corum": ["crum", "corum"],
            "denizli": ["denzli", "denizl", "dnizli", "denzli", "denizli"],
            "diyarbakir": ["diyabakir", "diyar", "diyarbakir"],
            "edirne": ["edrne", "edirne"],
            "elazig": ["elazi", "elazig"],
            "erzincan": ["erzc", "erzincan"],
            "erzurum": ["erzcan", "erzurum"],
            "eskisehir": ["esksehir", "eskisehir"],
            "gaziantep": ["gaziantep", "antep"],
            "giresun": ["gresun", "giresun"],
            "gumushane": ["gmushane", "gumushane"],
            "hakkari": ["hkr", "hakkari"],
            "hatay": ["hty", "antakya", "hatay"],
            "isparta": ["isp", "isparta"],
            "mersin": ["icel", "mersin", "mersn", "mrs"],
            "istanbul": ["ist", "istnbl", "istanbl", "isanbul", "istnbul", "istanbul"],
            "izmir": ["izm", "izmr", "zmr", "izmir"],
            "kars": ["krs", "kars"],
            "kastamonu": ["kas", "kastamonu"],
            "kayseri": ["kay", "kayseri"],
            "kirklareli": ["kirklareli"],
            "kirsehir": ["kir", "kirsehir"],
            "kocaeli": ["kocaeli", "izmit"],
            "konya": ["kon", "konya"],
            "kutahya": ["kutahy", "kutahya"],
            "malatya": ["malatya"],
            "manisa": ["mnisa", "manisa"],
            "kahramanmaras": ["maras", "k.maras", "kahramanmaras"],
            "mardin": ["mardn", "mardin"],
            "mugla": ["mugl", "mugla"],
            "mus": ["mus"],
            "nevsehir": ["nevsehr", "nevsehir"],
            "nigde": ["nigd", "nigde"],
            "ordu": ["ord", "ordu"],
            "rize": ["riz", "rze", "rize"],
            "sakarya": ["sakrya", "adapazari", "sakarya"],
            "samsun": ["samsn", "samsun"],
            "siirt": ["siirt", "sirt"],
            "sinop": ["sinop", "snp"],
            "sivas": ["sivs", "sivas"],
            "tekirdag": ["tekrdag", "tekirdag"],
            "tokat": ["tokt", "tokat"],
            "trabzon": ["trab", "trbz", "trabzon"],
            "tunceli": ["tun", "tunceli", "dersim"],
            "sanliurfa": ["urfa", "s urfa", "sanli urfa", "sanliurfa"],
            "usak": ["usk", "usak"],
            "van": ["van"],
            "yozgat": ["yzgt", "yozgt", "yozgat"],
            "zonguldak": ["znguldak", "zonguldak"],
            "aksaray": ["aksry", "aksaray"],
            "bayburt": ["baybrt", "bayburt"],
            "karaman": ["kraman", "karamn", "karaman"],
            "kirikkale": ["kirikkal", "kirikkale"],
            "batman": ["batmn", "batman"],
            "sirnak": ["srnak", "sirnk", "sirnak"],
            "bartin": ["bartn", "brtin", "bartin"],
            "ardahan": ["ardahn", "ardhan", "ardaha", "ardahan"],
            "igdir": ["igdr", "igir", "igdir"],
            "yalova": ["yalov", "ylova", "yalva", "yalova"],
            "karabuk": ["krbk", "karabuk"],
            "kilis": ["kils", "klis", "kilis"],
            "osmaniye": ["osmaniy", "osmniye", "osmaniye"],
            "duzce": ["dzce", "duzc", "duzce"]
        }
    
        # Loop through all cities
        for city in self.cities_list:
            # Add the original
            self.cities_variations[city] = city
            
            # Add variations from city_abbreviations
            if city in city_abbreviations:
                for var in city_abbreviations[city]:
                    self.cities_variations[var] = city
            
            # Add common misspellings
            common_misspellings = {
                'istanbul': ['istambul', 'istanbul'],
                'izmir': ['ismir', 'izmır'],
                'ankara': ['ankara', 'ankra'],
                'antalya': ['antalia', 'antayla'],
                'bursa': ['bursa', 'burs'],
                'adana': ['adana', 'adna'],
                'konya': ['konya', 'knya'],
                'gaziantep': ['gaziantep', 'gaziantp'],
                'mersin': ['mersin', 'mersn'],
                'kayseri': ['kayseri', 'kayser']
            }
            
            if city in common_misspellings:
                for misspelling in common_misspellings[city]:
                    self.cities_variations[misspelling] = city
    
    def _is_separate_word(self, text: str, word: str, position: int) -> bool:
        """Check if a word appears as a separate word in the text, not as part of another word."""
        # Create a regex pattern that matches the word as a separate word
        pattern = r'(^|\s)' + re.escape(word) + r'($|\s)'
        return bool(re.search(pattern, text))
    
    def extract_city(self, normalized_address: str) -> Optional[str]:
        """Extract city name from normalized address, ensuring abbreviations are separate words."""
        if not normalized_address:
            return None
        
        # Split address into words
        words = normalized_address.split()
        
        # Check each word and combinations of words
        for i, word in enumerate(words):
            # Check single word - only match if it's a valid city variation
            if word in self.cities_variations:
                return self.cities_variations[word]
            
            # Check two-word combinations
            if i < len(words) - 1:
                two_word = f"{word} {words[i+1]}"
                if two_word in self.cities_variations:
                    return self.cities_variations[two_word]
            
            # Check three-word combinations
            if i < len(words) - 2:
                three_word = f"{word} {words[i+1]} {words[i+2]}"
                if three_word in self.cities_variations:
                    return self.cities_variations[three_word]
        
        # Additional check for city names that might be part of longer words
        # but only match if they appear as separate words
        for city_var, original_city in self.cities_variations.items():
            # Skip very short abbreviations to avoid false positives
            if len(city_var) < 3:
                continue
                
            # Check if the city variation appears as a separate word
            if self._is_separate_word(normalized_address, city_var, 0):
                return original_city
        
        return None
    
    def process_normalized_addresses(self, input_file: str, normalized_column: str = 'normalized_address') -> pd.DataFrame:
        """Process normalized addresses from CSV file."""
        try:
            # Read the input CSV
            df = pd.read_csv(input_file, encoding='utf-8')
            print(f"Loaded {len(df)} addresses from {input_file}")
            
            # Check if normalized address column exists
            if normalized_column not in df.columns:
                print(f"Warning: Column '{normalized_column}' not found. Available columns: {list(df.columns)}")
                # Try to find normalized address column
                possible_cols = [col for col in df.columns if 'normalized' in col.lower()]
                if possible_cols:
                    normalized_column = possible_cols[0]
                    print(f"Using column '{normalized_column}' instead")
                else:
                    raise ValueError("No normalized address column found")
            
            print("Extracting cities from normalized addresses...")
            df[normalized_column] = df[normalized_column].fillna("").astype(str)
            
            df['extracted_city'] = df[normalized_column].progress_apply(self.extract_city)
            
            # Add statistics
            total_addresses = len(df)
            city_extracted_count = df['extracted_city'].notna().sum()
            
            print(f"\nProcessing Results:")
            print(f"Total addresses: {total_addresses}")
            print(f"Cities extracted: {city_extracted_count}")
            print(f"City extraction rate: {city_extracted_count/total_addresses*100:.1f}%")
            
            return df
            
        except Exception as e:
            print(f"Error processing addresses: {e}")
            raise
    
    def save_results(self, df: pd.DataFrame, output_prefix: str = "extracted_cities"):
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
                "processing_summary": {
                    "total_addresses": len(df),
                    "cities_extracted": df['extracted_city'].notna().sum(),
                    "city_extraction_rate": f"{df['extracted_city'].notna().sum()/len(df)*100:.1f}%"
                },
                "extracted_cities": df['extracted_city'].value_counts().to_dict()
            }
            
            summary_filename = f"{output_prefix}_summary.json"
            with open(summary_filename, 'w', encoding='utf-8') as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)
            print(f"Summary saved to {summary_filename}")
            
        except Exception as e:
            print(f"Error saving results: {e}")
            raise


def main():
    """Main function to run the city extraction tool."""
    # Initialize the extractor
    extractor = TurkishCityExtractor("address_dataset/iller.csv")
    
    # Example usage
    input_file = "train_normalized_addresses.csv"  # Change this to your normalized addresses file
    
    try:
        # Process normalized addresses
        results_df = extractor.process_normalized_addresses(input_file, normalized_column='normalized_address')
        
        # Save results
        extractor.save_results(results_df, "train_extracted_cities")
        
        # Display sample results
        print("\nSample Results:")
        print("="*80)
        sample_size = min(10, len(results_df))
        for i in range(sample_size):
            row = results_df.iloc[i]
            print(f"\nNormalized: {row.get('normalized_address', 'N/A')}")
            print(f"City: {row.get('extracted_city', 'Not found')}")
        
    except Exception as e:
        print(f"Error in main execution: {e}")


if __name__ == "__main__":
    main()