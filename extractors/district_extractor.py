import pandas as pd
import json
import re
from typing import Dict, List, Optional, Tuple, Set
from tqdm import tqdm

tqdm.pandas()

class TurkishDistrictExtractor:
    def __init__(self, districts_file_path: str = "address_dataset/ilceler.csv"):
        """Initialize the district extractor with Turkish districts data (English lowercase only)."""
        self.districts_df = None
        self.districts_list = []
        self.districts_variations = {}
        self.city_districts = {}  # Maps city -> list of districts
        self.district_to_city = {}  # Maps district -> city
        
        # Neighborhood indicators to avoid false matches
        # These are the NORMALIZED forms that result from the address normalization process
        self.neighborhood_indicators = {
            # Neighborhood / Mahalle (normalized forms)
            'mahallesi', 'mahalle',
            
            # Street / Sokak (normalized forms)
            'sokak', 'sokagi',
            
            # Avenue / Cadde (normalized forms)
            'caddesi', 'cadde',
            
            # Boulevard / Bulvar (normalized forms)
            'bulvari', 'bulvar',
            
            # Road / Yol (normalized forms)
            'yolu', 'yol',
            
            # Passage / Lane / Park (normalized forms)
            'gecidi', 'gecit', 'parki', 'park',
            
            # Apartment / Building (normalized forms)
            'apartmani', 'apartman', 'sitesi', 'site', 'blok', 'avm', 'alisveris mer', 'alisveris merkezi', 'alisveris merkez',
            
            # Floor / Unit / Number (normalized forms)
            'kat', 'daire', 'numara', 'no',
            
            # Village / Location (normalized forms)
            'koyu', 'koy', 'mevkii', 'mevki', 'cikmazi', 'cikmaz',
            
            # Geographic features (normalized forms)
            'ovasi', 'ova', 'deresi', 'dere', 'tepesi', 'tepe',
            
            # Commercial / Workplaces (normalized forms)
            'ishani', 'plaza', 'merkezi', 'merkez', 'sanayi', 'osb',
            'market', 'manav', 'bakkal', 'kuyumcu', 'pazari', 'pazar',
            
            # Institutions (normalized forms)
            'universitesi', 'okulu', 'ilkokulu', 'lisesi', 'anaokulu', 'kresi', 'yuksekokulu',
            'hastanesi', 'poliklinigi', 'belediyesi', 'mudurlugu', 'kaymakamligi', 'valiligi',
            'karakolu', 'camii', 'mescidi',
            
            # Directional and relational terms (normalized forms)
            'ustu', 'alti', 'arkasi', 'onu', 'yani', 'karsisi', 'ici', 'disi', 'kapi',
            
            # Housing types (normalized forms)
            'evi', 'ev', 'konutlari', 'konut', 'evleri', 'lojmani', 'rezidans', 'kulesi'
        }

        
        # District indicators to confirm matches
        self.district_indicators = {'ilçesi', 'ilce', 'district'}
        
        self.load_districts_data(districts_file_path)
        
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
    
    def load_districts_data(self, file_path: str):
        """Load Turkish districts data from CSV file and convert to English lowercase."""
        try:
            self.districts_df = pd.read_csv(file_path, encoding='utf-8')
            if 'ilAdi' in self.districts_df.columns and 'ilceAdi' in self.districts_df.columns:
                # Convert to English lowercase
                for _, row in self.districts_df.iterrows():
                    city = self._to_english_lowercase(row['ilAdi'])
                    district = self._to_english_lowercase(row['ilceAdi'])
                    
                    # Store district
                    self.districts_list.append(district)
                    
                    # Map district to city
                    self.district_to_city[district] = city
                    
                    # Group districts by city
                    if city not in self.city_districts:
                        self.city_districts[city] = []
                    self.city_districts[city].append(district)
                
                self._create_district_variations()
                print(f"Loaded {len(self.districts_list)} districts from {file_path}")
                print(f"Covering {len(self.city_districts)} cities")
            else:
                print(f"Warning: Required columns not found in {file_path}")
                print(f"Expected: 'ilAdi', 'ilceAdi'. Found: {self.districts_df.columns.tolist()}")
                self._use_fallback_districts()
        except FileNotFoundError:
            print(f"Districts file not found: {file_path}")
            print("Using fallback district list...")
            self._use_fallback_districts()
        except Exception as e:
            print(f"Error loading districts data: {e}")
            self._use_fallback_districts()
    
    def _use_fallback_districts(self):
        """Use a fallback list of major Turkish districts in English lowercase."""
        # Major districts for popular cities
        fallback_districts_data = {
            'istanbul': ['adalar', 'arnavutkoy', 'atasehir', 'avcilar', 'bagcilar', 'bahcelievler', 'bakirkoy', 
                        'basaksehir', 'bayrampasa', 'besiktas', 'beykoz', 'beylikduzu', 'beyoglu', 'buyukcekmece',
                        'catalca', 'cekmece', 'esenler', 'esenyurt', 'eyup', 'fatih', 'gaziosmanpasa', 'gungoren',
                        'kadikoy', 'kagithane', 'kartal', 'kucukcekmece', 'maltepe', 'pendik', 'sancaktepe',
                        'sariyer', 'silivri', 'sisli', 'sultanbeyli', 'sultangazi', 'tuzla', 'umraniye',
                        'uskudar', 'zeytinburnu'],
            'ankara': ['akyurt', 'altindag', 'ayas', 'bala', 'beypazari', 'camlidere', 'cankaya', 'cubuk',
                      'elmdag', 'etimesgut', 'evren', 'golbasi', 'gudul', 'haymana', 'kalecik', 'kizilcahamam',
                      'mamak', 'nallihan', 'polatli', 'pursaklar', 'sincan', 'yenimahalle'],
            'izmir': ['aliaga', 'balcova', 'bayindir', 'bayrakli', 'bergama', 'bornova', 'buca', 'cesme',
                     'cigli', 'dikili', 'foca', 'gaziemir', 'guzelbahce', 'karabaglar', 'karaburun', 'karsiyaka',
                     'kemalpasa', 'kinik', 'kiraz', 'konak', 'menderes', 'menemen', 'narlidere', 'odemis',
                     'seferihisar', 'selcuk', 'tire', 'torbali', 'urla'],
            'bursa': ['buyukorhan', 'gemlik', 'gursu', 'harmancik', 'inegol', 'iznik', 'karacabey', 'keles',
                     'kestel', 'mudanya', 'mustafakemalpasa', 'nilufer', 'orhaneli', 'orhangazi', 'osmangazi',
                     'yenisehir', 'yildirim'],
            'antalya': ['akseki', 'aksu', 'alanya', 'demre', 'dosemealti', 'elmali', 'finike', 'gazipasa',
                       'gundogmus', 'ibradi', 'kas', 'kemer', 'kepez', 'konyaalti', 'korkuteli', 'kumluca',
                       'manavgat', 'muratpasa', 'serik']
        }
        
        self.districts_list = []
        self.city_districts = fallback_districts_data
        self.district_to_city = {}
        
        for city, districts in fallback_districts_data.items():
            for district in districts:
                self.districts_list.append(district)
                self.district_to_city[district] = city
        
        self._create_district_variations()
        print(f"Using fallback districts list with {len(self.districts_list)} districts")
    
    def _create_district_variations(self):
        """Create variations of district names in English lowercase - OPTIMIZED."""
        self.districts_variations = {}
        
        # Initialize with original district names first
        for district in self.districts_list:
            self.districts_variations[district] = district
        
        # Pre-defined common variations (only the most important ones)
        common_variations = {
        }
        
        # Add only the most common variations to avoid bloating the dictionary
        for original_district, variations in common_variations.items():
            if original_district in self.districts_list:
                for variation in variations:
                    self.districts_variations[variation] = original_district
    
    def _is_separate_word(self, text: str, word: str) -> bool:
        """Check if a word appears as a separate word in the text, not as part of another word."""
        # Create a regex pattern that matches the word as a separate word
        pattern = r'(^|\s)' + re.escape(word) + r'($|\s)'
        return bool(re.search(pattern, text))
    
    def _extract_with_context(self, normalized_address: str, districts_to_check: Set[str]) -> Optional[str]:
        """Extract district with context checking to avoid false positives."""
        if not normalized_address:
            return None
            
        words = normalized_address.split()
        
        # Check multi-word districts first (3, 2, then 1 words)
        for n in [3, 2, 1]:
            for i in range(0, len(words) - n + 1):
                # Create n-gram
                ngram = " ".join(words[i:i+n])
                
                # Check if ngram is a district variation
                if ngram in self.districts_variations:
                    district_candidate = self.districts_variations[ngram]
                    
                    # Check if this district is in our allowed set
                    if district_candidate not in districts_to_check:
                        continue
                    
                    # Check context to avoid false positives
                    next_word = words[i+n] if i+n < len(words) else None
                    prev_word = words[i-1] if i-1 >= 0 else None
                    
                    # Skip if followed by neighborhood indicator (likely a neighborhood, not district)
                    if next_word and next_word in self.neighborhood_indicators:
                        continue
                        
                    # Stronger validation if we have a previous word
                    if prev_word and prev_word in self.district_indicators:
                        # If preceded by district indicator, this is a strong candidate
                        return district_candidate
                    
                    # If we reach here, it's a potential match
                    return district_candidate
        
        return None
    
    def extract_district(self, normalized_address: str, extracted_city: str = None) -> Optional[str]:
        """Extract district name from normalized address with enhanced validation."""
        if not normalized_address:
            return None
        
        # Determine which districts to check based on city context
        if extracted_city and extracted_city in self.city_districts:
            # First try: districts from the specific city only
            districts_to_check = set(self.city_districts[extracted_city])
            district = self._extract_with_context(normalized_address, districts_to_check)
            if district:
                return district
            
            # Second try: all districts if city-specific search failed
            districts_to_check = set(self.districts_list)
            district = self._extract_with_context(normalized_address, districts_to_check)
            if district:
                # Verify the found district's city matches our extracted city
                district_city = self.district_to_city.get(district)
                if district_city == extracted_city:
                    return district
                # If they don't match, continue to third try
        else:
            # No city context, check all districts
            districts_to_check = set(self.districts_list)
            district = self._extract_with_context(normalized_address, districts_to_check)
            if district:
                return district
        
        # Third try: relaxed matching without context checks for difficult cases
        words = normalized_address.split()
        for n in [3, 2, 1]:
            for i in range(0, len(words) - n + 1):
                ngram = " ".join(words[i:i+n])
                if ngram in self.districts_variations:
                    district_candidate = self.districts_variations[ngram]
                    
                    # For the third try, we're more permissive but still check basic context
                    next_word = words[i+n] if i+n < len(words) else None
                    
                    # Still avoid obvious neighborhood matches
                    if next_word and next_word in self.neighborhood_indicators:
                        continue
                        
                    return district_candidate
        
        return None
    
    def process_addresses(self, input_file: str, address_column: str = 'address', 
                         normalized_column: str = 'normalized_address', 
                         city_column: str = 'extracted_city') -> pd.DataFrame:
        """Process addresses from CSV file with existing normalization."""
        try:
            # Read the input CSV
            df = pd.read_csv(input_file, encoding='utf-8')
            print(f"Loaded {len(df)} addresses from {input_file}")
            
            # Check if required columns exist
            required_columns = [normalized_column]
            missing_columns = [col for col in required_columns if col not in df.columns]
            
            if missing_columns:
                print(f"Warning: Required columns not found: {missing_columns}")
                print(f"Available columns: {list(df.columns)}")
                raise ValueError(f"Missing required columns: {missing_columns}")
            
            # Check if city column exists
            has_city_column = city_column in df.columns
            if not has_city_column:
                print(f"Warning: City column '{city_column}' not found. Will extract districts without city filtering.")
            
            print("Extracting districts...")
            
            # Ensure column is string and handle NaN    
            df[normalized_column] = df[normalized_column].fillna("").astype(str)

            df['extracted_district'] = df[normalized_column].progress_apply(self.extract_district)

            # Process in chunks for better memory usage
            chunk_size = 1000
            districts = []
            
            for i in range(0, len(df), chunk_size):
                chunk = df.iloc[i:i+chunk_size]
                chunk_districts = []
                
                for _, row in chunk.iterrows():
                    if has_city_column:
                        district = self.extract_district(
                            row[normalized_column], 
                            row[city_column] if pd.notna(row[city_column]) else None
                        )
                    else:
                        district = self.extract_district(row[normalized_column])
                    chunk_districts.append(district)
                
                districts.extend(chunk_districts)
                if i % (chunk_size * 10) == 0:  # Progress every 10k rows
                    print(f"Processed {min(i + chunk_size, len(df))}/{len(df)} addresses...")
            
            df['extracted_district'] = districts
            
            # Add statistics
            total_addresses = len(df)
            district_extracted_count = df['extracted_district'].notna().sum()
            
            print(f"\nProcessing Results:")
            print(f"Total addresses: {total_addresses}")
            print(f"Districts extracted: {district_extracted_count}")
            print(f"District extraction rate: {district_extracted_count/total_addresses*100:.1f}%")
            
            # Show top districts found
            if district_extracted_count > 0:
                top_districts = df['extracted_district'].value_counts().head(10)
                print(f"\nTop 10 districts found:")
                for district, count in top_districts.items():
                    city = self.district_to_city.get(district, 'Unknown')
                    print(f"  {district} ({city}): {count}")
            
            return df
            
        except Exception as e:
            print(f"Error processing addresses: {e}")
            raise
    
    def save_results(self, df: pd.DataFrame, output_prefix: str = "addresses_with_districts"):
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
                    "districts_extracted": df['extracted_district'].notna().sum(),
                    "district_extraction_rate": f"{df['extracted_district'].notna().sum()/len(df)*100:.1f}%",
                    "cities_with_districts": len(df[df['extracted_district'].notna()]['district_city'].unique()) if 'district_city' in df.columns else 0
                },
                "extracted_districts": df['extracted_district'].value_counts().to_dict(),
                "districts_by_city": {}
            }
            
            # Group districts by city
            if 'district_city' in df.columns:
                district_city_counts = df[df['extracted_district'].notna()].groupby('district_city')['extracted_district'].value_counts()
                for (city, district), count in district_city_counts.items():
                    if city not in summary["districts_by_city"]:
                        summary["districts_by_city"][city] = {}
                    summary["districts_by_city"][city][district] = count
            
            summary_filename = f"{output_prefix}_summary.json"
            with open(summary_filename, 'w', encoding='utf-8') as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)
            print(f"Summary saved to {summary_filename}")
            
        except Exception as e:
            print(f"Error saving results: {e}")
            raise


def main():
    """Main function to run the district extraction tool."""
    # Initialize the extractor
    extractor = TurkishDistrictExtractor("address_dataset/ilceler.csv")
    
    # Example usage - use the output from the city extraction script
    input_file = "train_extracted_cities.csv"  # Output from the first script
    
    try:
        # Process addresses (use existing normalized addresses and extracted cities)
        results_df = extractor.process_addresses(
            input_file, 
            address_column='address',
            normalized_column='normalized_address',
            city_column='extracted_city'
        )
        
        # Save results
        extractor.save_results(results_df, "train_addresses_with_districts")
        
        # Display sample results
        print("\nSample Results:")
        print("="*100)
        sample_size = min(10, len(results_df))
        for i in range(sample_size):
            row = results_df.iloc[i]
            print(f"\nOriginal: {row.get('address', 'N/A')}")
            print(f"Normalized: {row.get('normalized_address', 'N/A')}")
            print(f"City: {row.get('extracted_city', 'Not found')}")
            print(f"District: {row.get('extracted_district', 'Not found')}")
            if 'district_city' in row:
                print(f"District City: {row.get('district_city', 'N/A')}")
        
        # Show validation - check if district cities match extracted cities
        if 'extracted_city' in results_df.columns and 'district_city' in results_df.columns:
            print("\n" + "="*50)
            print("VALIDATION RESULTS:")
            print("="*50)
            
            # Count matches and mismatches
            both_present = results_df[
                (results_df['extracted_city'].notna()) & 
                (results_df['extracted_district'].notna())
            ]
            
            if len(both_present) > 0:
                matches = both_present[both_present['extracted_city'] == both_present['district_city']]
                mismatches = both_present[both_present['extracted_city'] != both_present['district_city']]
                
                print(f"Addresses with both city and district: {len(both_present)}")
                print(f"Matching city-district pairs: {len(matches)}")
                print(f"Mismatching city-district pairs: {len(mismatches)}")
                
                if len(mismatches) > 0:
                    print(f"\nSample mismatches:")
                    for i, (_, row) in enumerate(mismatches.head(5).iterrows()):
                        print(f"  {i+1}. City: {row['extracted_city']} | District: {row['extracted_district']} | District's City: {row['district_city']}")
        
    except Exception as e:
        print(f"Error in main execution: {e}")


if __name__ == "__main__":
    main()