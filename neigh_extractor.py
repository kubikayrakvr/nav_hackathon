import pandas as pd
import json
import re
from typing import Dict, List, Optional, Tuple, Set
from tqdm import tqdm
import numpy as np

tqdm.pandas()

class TurkishNeighborhoodExtractor:
    def __init__(self, neighborhoods_file_path: str = "address_dataset/mahalleler.csv"):
        """Initialize the neighborhood extractor with Turkish neighborhoods data (English lowercase only)."""
        self.neighborhoods_df = None
        self.neighborhoods_list = []
        self.neighborhoods_variations = {}
        self.city_neighborhoods = {}  # Maps city -> list of neighborhoods
        self.district_neighborhoods = {}  # Maps (city, district) -> list of neighborhoods
        self.city_district_neighborhoods = {}  # Maps city -> district -> list of neighborhoods
        self.neighborhood_to_context = {}  # Maps neighborhood -> (city, district, type)
        # NEW: Track all possible contexts for neighborhoods that appear in multiple places
        self.neighborhood_to_all_contexts = {}  # Maps neighborhood -> [(city, district, type), ...]
        
        # Neighborhood type indicators - these help identify what type of place we're looking at
        self.neighborhood_types = {
            'mahallesi': 'mahalle',
            'mahalle': 'mahalle',
            'koyu': 'koy',
            'koy': 'koy',
            'beldesi': 'belde',
            'belde': 'belde',
            'mezrasi': 'mezra',
            'mezra': 'mezra',
            'mevkii': 'mevki',
            'mevki': 'mevki'
        }
        
        # Words that should NOT be considered neighborhoods
        self.exclude_words = {
            # Street types
            'sokak', 'sokagi', 'caddesi', 'cadde', 'bulvari', 'bulvar', 'yolu', 'yol',
            'gecidi', 'gecit', 'parki', 'park',
            
            # Building types
            'apartmani', 'apartman', 'sitesi', 'site', 'blok', 'ishani', 'plaza', 'avm', 'alisveris mer', 'alisveris merkezi', 'alisveris merkez',
            'merkezi', 'merkez', 'kulesi', 'kule',
            
            # Institutional
            'universitesi', 'okulu', 'ilkokulu', 'lisesi', 'anaokulu', 'kresi', 'yuksekokulu',
            'hastanesi', 'poliklinigi', 'belediyesi', 'mudurlugu', 'kaymakamligi', 'valiligi',
            'karakolu', 'camii', 'mescidi',
                        
            # Numeric/structural
            'kat', 'daire', 'numara', 'no',
            
            # Directional
            'ustu', 'alti', 'arkasi', 'onu', 'yani', 'karsisi', 'ici', 'disi', 'kapi',

            # Generic location terms (when alone)
            'merkez', 'center', 'orta',
        }
        
        self.load_neighborhoods_data(neighborhoods_file_path)
        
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
    
    def _clean_neighborhood_name(self, neighborhood: str) -> str:
        """Clean and normalize neighborhood name."""
        if not neighborhood:
            return ""
            
        # Convert to English lowercase
        neighborhood = self._to_english_lowercase(neighborhood)
        
        # Remove extra spaces and punctuation
        neighborhood = re.sub(r'[^\w\s]', ' ', neighborhood)
        neighborhood = re.sub(r'\s+', ' ', neighborhood).strip()
        
        return neighborhood
    
    def load_neighborhoods_data(self, file_path: str):
        """Load Turkish neighborhoods data from CSV file and convert to English lowercase."""
        try:
            self.neighborhoods_df = pd.read_csv(file_path, encoding='utf-8')
            required_cols = ['ilAdi', 'ilceAdi', 'mahalleAdi']
            
            if all(col in self.neighborhoods_df.columns for col in required_cols):
                print(f"Loading neighborhoods from {file_path}...")
                
                # Process each neighborhood record
                for _, row in self.neighborhoods_df.iterrows():
                    city = self._to_english_lowercase(row['ilAdi'])
                    district = self._to_english_lowercase(row['ilceAdi'])
                    neighborhood_raw = str(row['mahalleAdi'])
                    
                    # Clean the neighborhood name
                    neighborhood_clean = self._clean_neighborhood_name(neighborhood_raw)
                    
                    if not neighborhood_clean:
                        continue
                    
                    # Determine neighborhood type and extract clean name
                    neighborhood_type = 'mahalle'  # default
                    neighborhood_name = neighborhood_clean
                    
                    # Check for specific type indicators
                    for indicator, ntype in self.neighborhood_types.items():
                        if indicator in neighborhood_clean:
                            neighborhood_type = ntype
                            # Remove the type indicator to get clean name
                            neighborhood_name = re.sub(r'\b' + indicator + r'\b', '', neighborhood_clean)
                            neighborhood_name = re.sub(r'\s+', ' ', neighborhood_name).strip()
                            break
                    
                    # Handle compound names (like "ÇAMLICA KÖYÜ, MERKEZ MEVKİİ")
                    if ',' in neighborhood_name:
                        parts = [part.strip() for part in neighborhood_name.split(',')]
                        main_name = parts[0]
                        sub_name = parts[1] if len(parts) > 1 else ""
                        
                        # Use the main part as the neighborhood name
                        neighborhood_name = main_name
                        
                        # If sub_name contains mevkii, it might be a sub-location
                        if 'mevkii' in sub_name or 'mevki' in sub_name:
                            # Create a combined name for better matching
                            combined_name = f"{main_name} {sub_name}".strip()
                            if combined_name != neighborhood_name:
                                # Add both variations
                                self._add_neighborhood_data(city, district, combined_name, neighborhood_type)
                    
                    # Skip if name is too generic or in exclude list
                    if (neighborhood_name in self.exclude_words or 
                        len(neighborhood_name) < 2 or
                        neighborhood_name.isdigit()):
                        continue
                    
                    # Add to data structures
                    self._add_neighborhood_data(city, district, neighborhood_name, neighborhood_type)
                
                self._create_neighborhood_variations()
                self._analyze_neighborhood_duplicates()  # NEW: Analyze duplicates
                
                print(f"Loaded {len(self.neighborhoods_list)} neighborhoods from {file_path}")
                print(f"Covering {len(self.city_neighborhoods)} cities")
                print(f"Covering {len(self.district_neighborhoods)} city-district combinations")
                
            else:
                print(f"Warning: Required columns not found in {file_path}")
                print(f"Expected: {required_cols}. Found: {self.neighborhoods_df.columns.tolist()}")
                self._use_fallback_neighborhoods()
                
        except FileNotFoundError:
            print(f"Neighborhoods file not found: {file_path}")
            print("Using fallback neighborhood list...")
            self._use_fallback_neighborhoods()
        except Exception as e:
            print(f"Error loading neighborhoods data: {e}")
            self._use_fallback_neighborhoods()
    
    def _add_neighborhood_data(self, city: str, district: str, neighborhood: str, neighborhood_type: str):
        """Add neighborhood data to internal structures."""
        # Add to main list (only if not already there)
        if neighborhood not in self.neighborhoods_list:
            self.neighborhoods_list.append(neighborhood)
        
        # Track ALL contexts for this neighborhood (NEW)
        if neighborhood not in self.neighborhood_to_all_contexts:
            self.neighborhood_to_all_contexts[neighborhood] = []
        
        context = (city, district, neighborhood_type)
        if context not in self.neighborhood_to_all_contexts[neighborhood]:
            self.neighborhood_to_all_contexts[neighborhood].append(context)
        
        # Keep the first occurrence as primary context (for backward compatibility)
        if neighborhood not in self.neighborhood_to_context:
            self.neighborhood_to_context[neighborhood] = context
        
        # Group by city
        if city not in self.city_neighborhoods:
            self.city_neighborhoods[city] = []
        if neighborhood not in self.city_neighborhoods[city]:
            self.city_neighborhoods[city].append(neighborhood)
        
        # Group by city-district
        city_district_key = (city, district)
        if city_district_key not in self.district_neighborhoods:
            self.district_neighborhoods[city_district_key] = []
        if neighborhood not in self.district_neighborhoods[city_district_key]:
            self.district_neighborhoods[city_district_key].append(neighborhood)
        
        # Nested city->district->neighborhoods structure
        if city not in self.city_district_neighborhoods:
            self.city_district_neighborhoods[city] = {}
        if district not in self.city_district_neighborhoods[city]:
            self.city_district_neighborhoods[city][district] = []
        if neighborhood not in self.city_district_neighborhoods[city][district]:
            self.city_district_neighborhoods[city][district].append(neighborhood)
    
    def _analyze_neighborhood_duplicates(self):
        """NEW: Analyze and report neighborhoods that appear in multiple locations."""
        duplicates = {name: contexts for name, contexts in self.neighborhood_to_all_contexts.items() 
                     if len(contexts) > 1}
        
        if duplicates:
            print(f"\nFound {len(duplicates)} neighborhoods that exist in multiple locations:")
            for name, contexts in list(duplicates.items())[:10]:  # Show first 10
                print(f"  {name}: {len(contexts)} locations")
                for city, district, ntype in contexts[:3]:  # Show first 3 locations
                    print(f"    - {city}/{district} ({ntype})")
    
    def _use_fallback_neighborhoods(self):
        """Use a fallback list of common Turkish neighborhoods."""
        fallback_neighborhoods = {
            ('istanbul', 'kadikoy'): ['moda', 'fenerbahce', 'hasanpasa', 'caferaga', 'kozyatagi'],
            ('istanbul', 'besiktas'): ['levent', 'etiler', 'bebek', 'arnavutkoy', 'ortakoy'],
            ('istanbul', 'sisli'): ['mecidiyekoy', 'gayrettepe', 'kurtuluş', 'bomonti'],
            ('ankara', 'cankaya'): ['kizilay', 'kavaklidere', 'cebeci', 'aşagi ayranci'],
            ('izmir', 'konak'): ['alsancak', 'pasaport', 'akdeniz', 'guzelyali'],
            ('izmir', 'bornova'): ['egitim', 'doganlar', 'kazimdirik'],
            ('izmir', 'cesme'): ['alacati'],  # Add Alaçatı to Çeşme
        }
        
        self.neighborhoods_list = []
        self.city_neighborhoods = {}
        self.district_neighborhoods = {}
        self.city_district_neighborhoods = {}
        self.neighborhood_to_context = {}
        self.neighborhood_to_all_contexts = {}
        
        for (city, district), neighborhoods in fallback_neighborhoods.items():
            for neighborhood in neighborhoods:
                self._add_neighborhood_data(city, district, neighborhood, 'mahalle')
        
        self._create_neighborhood_variations()
        print(f"Using fallback neighborhoods list with {len(self.neighborhoods_list)} neighborhoods")
    
    def _create_neighborhood_variations(self):
        """Create variations of neighborhood names."""
        self.neighborhoods_variations = {}
        
        # Add original names - but now we need to handle duplicates
        for neighborhood in self.neighborhoods_list:
            if neighborhood not in self.neighborhoods_variations:
                self.neighborhoods_variations[neighborhood] = neighborhood
        
        # Create common variations
        for neighborhood in self.neighborhoods_list:
            words = neighborhood.split()
            
            # Single word neighborhoods - create abbreviations
            if len(words) == 1 and len(neighborhood) > 4:
                # Create abbreviated forms (first 3-4 characters)
                if len(neighborhood) >= 6:
                    abbrev = neighborhood[:4]
                    # Only add if it doesn't conflict with existing neighborhoods
                    if abbrev not in self.neighborhoods_variations and abbrev not in self.neighborhoods_list:
                        self.neighborhoods_variations[abbrev] = neighborhood
            
            # Multi-word neighborhoods - create variations
            elif len(words) > 1:
                # First word only
                first_word = words[0]
                if len(first_word) > 3 and first_word not in self.exclude_words:
                    # Only add if it doesn't conflict
                    if (first_word not in self.neighborhoods_variations and 
                        first_word not in self.neighborhoods_list):
                        self.neighborhoods_variations[first_word] = neighborhood
                
                # Last word only (if different from first)
                last_word = words[-1]
                if (last_word != first_word and len(last_word) > 3 and 
                    last_word not in self.exclude_words):
                    # Only add if it doesn't conflict
                    if (last_word not in self.neighborhoods_variations and 
                        last_word not in self.neighborhoods_list):
                        self.neighborhoods_variations[last_word] = neighborhood
    
    def _get_neighborhoods_to_search(self, city: str = None, district: str = None) -> Set[str]:
        """Get the set of neighborhoods to search based on available context."""
        if city and district:
            # Most specific: search within city-district
            city_district_key = (city, district)
            if city_district_key in self.district_neighborhoods:
                return set(self.district_neighborhoods[city_district_key])
            else:
                # If exact city-district combination doesn't exist, return empty set
                return set()
        
        if city:
            # Moderately specific: search within city
            if city in self.city_neighborhoods:
                return set(self.city_neighborhoods[city])
            else:
                # If city doesn't exist in our data, return empty set
                return set()
        
        # Least specific: search all neighborhoods
        return set(self.neighborhoods_list)
    
    def _find_best_neighborhood_match(self, neighborhood_candidate: str, extracted_city: str = None, 
                                    extracted_district: str = None) -> Optional[Tuple[str, str, str, str]]:
        """
        NEW: Find the best matching neighborhood considering context.
        Returns: (neighborhood, city, district, type) or None
        """
        if neighborhood_candidate not in self.neighborhood_to_all_contexts:
            return None
        
        all_contexts = self.neighborhood_to_all_contexts[neighborhood_candidate]
        
        # If only one context, return it
        if len(all_contexts) == 1:
            city, district, ntype = all_contexts[0]
            return neighborhood_candidate, city, district, ntype
        
        # Multiple contexts - find the best match
        best_match = None
        best_score = 0
        
        for city, district, ntype in all_contexts:
            score = 0
            
            # Exact city and district match (highest priority)
            if extracted_city and extracted_district:
                if city == extracted_city and district == extracted_district:
                    return neighborhood_candidate, city, district, ntype  # Perfect match
                elif city == extracted_city:
                    score = 2  # City match
                elif district == extracted_district:
                    score = 1  # District match only
            # Only city provided
            elif extracted_city and city == extracted_city:
                score = 2
            # Only district provided
            elif extracted_district and district == extracted_district:
                score = 1
            
            if score > best_score:
                best_score = score
                best_match = (neighborhood_candidate, city, district, ntype)
        
        # If we have a good match (score > 0), return it
        if best_score > 0:
            return best_match
        
        # No context match found - for global search, return the first context
        # This handles the case where we're doing a global search with no city/district context
        if not extracted_city and not extracted_district:
            city, district, ntype = all_contexts[0]
            return neighborhood_candidate, city, district, ntype
        
        # Context provided but no match found - return None
        return None
    
    def _extract_with_context(self, normalized_address: str, neighborhoods_to_search: Set[str],
                            extracted_city: str = None, extracted_district: str = None) -> Optional[Tuple[str, str, str, str]]:
        """
        MODIFIED: Extract neighborhood with context validation.
        Returns: (neighborhood, city, district, type) or None
        """
        if not normalized_address or not neighborhoods_to_search:
            return None
            
        words = normalized_address.split()
        
        # Check multi-word neighborhoods first (up to 4 words)
        for n in [4, 3, 2, 1]:
            for i in range(0, len(words) - n + 1):
                # Create n-gram
                ngram = " ".join(words[i:i+n])
                
                # Check if ngram matches any neighborhood variation
                if ngram in self.neighborhoods_variations:
                    neighborhood_candidate = self.neighborhoods_variations[ngram]
                    
                    # Check if this neighborhood is in our search set
                    if neighborhood_candidate not in neighborhoods_to_search:
                        continue
                    
                    # Context validation
                    next_word = words[i+n] if i+n < len(words) else None
                    prev_word = words[i-1] if i-1 >= 0 else None
                    
                    # Strong positive indicators
                    neighborhood_indicators = set(self.neighborhood_types.keys())
                    has_indicator = (next_word and next_word in neighborhood_indicators) or (prev_word and prev_word in neighborhood_indicators)
                    
                    # Avoid false positives from excluded words
                    if ngram in self.exclude_words:
                        continue
                    
                    # For single-word matches, be more cautious
                    if n == 1:
                        # Skip very short words without context
                        if len(ngram) < 4:
                            continue
                            
                        # Skip if it's a common word that could be anything
                        common_false_positives = {'merkez', 'center', 'orta', 'yeni', 'eski'}
                        if ngram in common_false_positives and not has_indicator:
                            continue
                    
                    # Find the best context match
                    match_result = self._find_best_neighborhood_match(
                        neighborhood_candidate, extracted_city, extracted_district
                    )
                    
                    if match_result:
                        return match_result
        
        return None
    
    def extract_neighborhood(self, normalized_address: str, extracted_city: str = None, 
                           extracted_district: str = None) -> Tuple[Optional[str], Optional[str], Optional[str], Optional[str]]:
        """
        FIXED: Extract neighborhood name from normalized address with city/district context.
        
        Search Logic (corrected):
        1. If both city and district are present: Search only in that specific city-district combination
        2. If only city is present: Search only within that city (across all its districts)  
        3. If neither city nor district is present: Search globally across all neighborhoods
        4. If no match is found in any of the above cases: Return NaN values
        
        Returns: (neighborhood, city, district, type) tuple
        """
        if not normalized_address:
            return np.nan, np.nan, np.nan, np.nan
        
        # Clean and validate inputs
        clean_city = None
        clean_district = None
        
        if extracted_city and extracted_city.strip():
            clean_city = self._to_english_lowercase(extracted_city.strip())
        
        if extracted_district and extracted_district.strip():
            clean_district = self._to_english_lowercase(extracted_district.strip())
        
        # Determine search strategy based on available context
        if clean_city and clean_district:
            # Strategy 1: Search within specific city-district combination
            neighborhoods_to_search = self._get_neighborhoods_to_search(clean_city, clean_district)
            if neighborhoods_to_search:  # Only proceed if this city-district combination exists
                result = self._extract_with_context(normalized_address, neighborhoods_to_search, clean_city, clean_district)
                if result:
                    return result
            # No fallback - if city-district combination doesn't exist or no match found, return NaN
            return np.nan, np.nan, np.nan, np.nan
        
        elif clean_city:
            # Strategy 2: Search within the entire city (all districts)
            neighborhoods_to_search = self._get_neighborhoods_to_search(clean_city, None)
            if neighborhoods_to_search:  # Only proceed if this city exists
                result = self._extract_with_context(normalized_address, neighborhoods_to_search, clean_city, None)
                if result:
                    return result
            # No fallback - if city doesn't exist or no match found, return NaN
            return np.nan, np.nan, np.nan, np.nan
        
        else:
            # Strategy 3: Global search (no location context available)
            all_neighborhoods = self._get_neighborhoods_to_search(None, None)
            result = self._extract_with_context(normalized_address, all_neighborhoods, None, None)
            if result:
                return result
            # No match found in global search
            return np.nan, np.nan, np.nan, np.nan
    
    def process_addresses(self, input_file: str, address_column: str = 'address',
                         normalized_column: str = 'normalized_address',
                         city_column: str = 'extracted_city',
                         district_column: str = 'extracted_district') -> pd.DataFrame:
        """Process addresses from CSV file with existing normalization and city/district data."""
        try:
            # Read the input CSV
            df = pd.read_csv(input_file, encoding='utf-8')
            print(f"Loaded {len(df)} addresses from {input_file}")
            
            # Check if required columns exist
            if normalized_column not in df.columns:
                print(f"Error: Required normalized address column '{normalized_column}' not found")
                print(f"Available columns: {list(df.columns)}")
                raise ValueError(f"Missing required column: {normalized_column}")
            
            # Check optional context columns
            has_city = city_column in df.columns
            has_district = district_column in df.columns
            
            if not has_city:
                print(f"Warning: City column '{city_column}' not found")
            if not has_district:
                print(f"Warning: District column '{district_column}' not found")
            
            print("Extracting neighborhoods...")
            
            df[normalized_column] = df[normalized_column].fillna("").astype(str)
            
            df['extracted_neighborhood'] = df[normalized_column].progress_apply(self.extract_neighborhood)
            # Process neighborhoods
            neighborhoods = []
            neighborhood_types = []
            neighborhood_cities = []
            neighborhood_districts = []
            match_confidence = []  # NEW: Track matching confidence
            
            for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing"):
                # Get context - handle NaN/empty values properly
                city = None
                district = None
                
                if has_city and pd.notna(row[city_column]) and str(row[city_column]).strip():
                    city = str(row[city_column]).strip()
                
                if has_district and pd.notna(row[district_column]) and str(row[district_column]).strip():
                    district = str(row[district_column]).strip()
                
                # Extract neighborhood - now returns tuple with proper NaN handling
                neighborhood, n_city, n_district, n_type = self.extract_neighborhood(
                    row[normalized_column], city, district
                )
                
                neighborhoods.append(neighborhood)
                neighborhood_types.append(n_type)
                neighborhood_cities.append(n_city)
                neighborhood_districts.append(n_district)
                
                # Calculate confidence based on context matching
                confidence = "none"
                if pd.notna(neighborhood):
                    if city and district and pd.notna(n_city) and pd.notna(n_district):
                        if n_city == self._to_english_lowercase(city) and n_district == self._to_english_lowercase(district):
                            confidence = "high"
                        elif n_city == self._to_english_lowercase(city):
                            confidence = "medium"
                        else:
                            confidence = "mismatch"
                    elif city and pd.notna(n_city):
                        if n_city == self._to_english_lowercase(city):
                            confidence = "medium"
                        else:
                            confidence = "mismatch"
                    elif not city and not district:
                        confidence = "global"
                    else:
                        confidence = "mismatch"
                
                match_confidence.append(confidence)
            
            # Add results to dataframe
            df['extracted_neighborhood'] = neighborhoods
            df['neighborhood_type'] = neighborhood_types
            df['neighborhood_city'] = neighborhood_cities
            df['neighborhood_district'] = neighborhood_districts
            df['neighborhood_confidence'] = match_confidence  # NEW
            
            # Statistics
            total_addresses = len(df)
            neighborhood_extracted_count = df['extracted_neighborhood'].notna().sum()
            
            print(f"\nProcessing Results:")
            print(f"Total addresses: {total_addresses}")
            print(f"Neighborhoods extracted: {neighborhood_extracted_count}")
            print(f"Neighborhood extraction rate: {neighborhood_extracted_count/total_addresses*100:.1f}%")
            
            # Confidence statistics
            if neighborhood_extracted_count > 0:
                confidence_dist = df['neighborhood_confidence'].value_counts()
                print(f"\nConfidence distribution:")
                for conf, count in confidence_dist.items():
                    print(f"  {conf}: {count}")
            
            # Show top neighborhoods found
            if neighborhood_extracted_count > 0:
                top_neighborhoods = df['extracted_neighborhood'].value_counts().head(10)
                print(f"\nTop 10 neighborhoods found:")
                for neighborhood, count in top_neighborhoods.items():
                    # Get the most common context for this neighborhood
                    neighborhood_data = df[df['extracted_neighborhood'] == neighborhood]
                    most_common_city = neighborhood_data['neighborhood_city'].mode().iloc[0] if len(neighborhood_data) > 0 else 'Unknown'
                    most_common_district = neighborhood_data['neighborhood_district'].mode().iloc[0] if len(neighborhood_data) > 0 else 'Unknown'
                    print(f"  {neighborhood} ({most_common_city}/{most_common_district}): {count}")
            
            # Show neighborhood types distribution
            if neighborhood_extracted_count > 0:
                type_dist = df['neighborhood_type'].value_counts()
                print(f"\nNeighborhood types distribution:")
                for ntype, count in type_dist.items():
                    print(f"  {ntype}: {count}")
            
            return df
            
        except Exception as e:
            print(f"Error processing addresses: {e}")
            raise
    
    def save_results(self, df: pd.DataFrame, output_prefix: str = "addresses_with_neighborhoods"):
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
            
            # Create comprehensive summary
            summary = {
                "processing_summary": {
                    "total_addresses": len(df),
                    "neighborhoods_extracted": df['extracted_neighborhood'].notna().sum(),
                    "neighborhood_extraction_rate": f"{df['extracted_neighborhood'].notna().sum()/len(df)*100:.1f}%"
                },
                "confidence_distribution": df['neighborhood_confidence'].value_counts().to_dict() if 'neighborhood_confidence' in df.columns else {},
                "extracted_neighborhoods": df['extracted_neighborhood'].value_counts().to_dict(),
                "neighborhood_types": df['neighborhood_type'].value_counts().to_dict() if 'neighborhood_type' in df.columns else {},
                "neighborhoods_by_city": {},
                "neighborhoods_by_district": {},
                "validation_stats": {
                    "high_confidence": len(df[df['neighborhood_confidence'] == 'high']) if 'neighborhood_confidence' in df.columns else 0,
                    "medium_confidence": len(df[df['neighborhood_confidence'] == 'medium']) if 'neighborhood_confidence' in df.columns else 0,
                    "low_confidence": len(df[df['neighborhood_confidence'] == 'low']) if 'neighborhood_confidence' in df.columns else 0,
                    "global_matches": len(df[df['neighborhood_confidence'] == 'global']) if 'neighborhood_confidence' in df.columns else 0,
                    "mismatches": len(df[df['neighborhood_confidence'] == 'mismatch']) if 'neighborhood_confidence' in df.columns else 0,
                }
            }
            
            # Group neighborhoods by city
            if 'neighborhood_city' in df.columns:
                neighborhood_city_counts = df[df['extracted_neighborhood'].notna()].groupby('neighborhood_city')['extracted_neighborhood'].value_counts()
                for (city, neighborhood), count in neighborhood_city_counts.items():
                    if city not in summary["neighborhoods_by_city"]:
                        summary["neighborhoods_by_city"][city] = {}
                    summary["neighborhoods_by_city"][city][neighborhood] = count
            
            # Group neighborhoods by district  
            if 'neighborhood_district' in df.columns:
                neighborhood_district_counts = df[df['extracted_neighborhood'].notna()].groupby('neighborhood_district')['extracted_neighborhood'].value_counts()
                for (district, neighborhood), count in neighborhood_district_counts.items():
                    if district not in summary["neighborhoods_by_district"]:
                        summary["neighborhoods_by_district"][district] = {}
                    summary["neighborhoods_by_district"][district][neighborhood] = count
            
            summary_filename = f"{output_prefix}_summary.json"
            with open(summary_filename, 'w', encoding='utf-8') as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)
            print(f"Summary saved to {summary_filename}")
            
        except Exception as e:
            print(f"Error saving results: {e}")
            raise


def main():
    """Main function to run the neighborhood extraction tool."""
    # Initialize the extractor
    extractor = TurkishNeighborhoodExtractor("address_dataset/mahalleler.csv")
    
    # Example usage - use the output from the district extraction script
    input_file = "test_addresses_with_districts.csv"  # Output from the district extraction script
    
    try:
        # Process addresses (use existing normalized addresses, cities, and districts)
        results_df = extractor.process_addresses(
            input_file,
            address_column='address',
            normalized_column='normalized_address', 
            city_column='extracted_city',
            district_column='extracted_district'
        )
        
        # Save results
        extractor.save_results(results_df, "test_addresses_with_neighborhoods")
        
        # Display sample results
        print("\nSample Results:")
        print("="*120)
        sample_size = min(10, len(results_df))
        for i in range(sample_size):
            row = results_df.iloc[i]
            print(f"\nOriginal: {row.get('address', 'N/A')}")
            print(f"Normalized: {row.get('normalized_address', 'N/A')}")
            print(f"City: {row.get('extracted_city', 'Not found')}")
            print(f"District: {row.get('extracted_district', 'Not found')}")
            print(f"Neighborhood: {row.get('extracted_neighborhood', 'Not found')}")
            print(f"Neighborhood City: {row.get('neighborhood_city', 'N/A')}")
            print(f"Neighborhood District: {row.get('neighborhood_district', 'N/A')}")
            print(f"Confidence: {row.get('neighborhood_confidence', 'N/A')}")
        
        # Enhanced Validation - check consistency between extracted data
        print("\n" + "="*60)
        print("VALIDATION RESULTS:")
        print("="*60)
        
        # Count complete extractions
        complete_extractions = results_df[
            (results_df['extracted_city'].notna()) &
            (results_df['extracted_district'].notna()) &
            (results_df['extracted_neighborhood'].notna())
        ]
        
        if len(complete_extractions) > 0:
            print(f"Addresses with complete city-district-neighborhood: {len(complete_extractions)}")
            
            # Check city consistency
            if 'neighborhood_city' in results_df.columns:
                city_matches = complete_extractions[
                    complete_extractions['extracted_city'] == complete_extractions['neighborhood_city']
                ]
                print(f"City-consistent extractions: {len(city_matches)} ({len(city_matches)/len(complete_extractions)*100:.1f}%)")
                
                # Show mismatches
                city_mismatches = complete_extractions[
                    complete_extractions['extracted_city'] != complete_extractions['neighborhood_city']
                ]
                if len(city_mismatches) > 0:
                    print(f"City mismatches: {len(city_mismatches)}")
                    print("Sample city mismatches:")
                    for i, (_, row) in enumerate(city_mismatches.head(3).iterrows()):
                        print(f"  {i+1}. Address: {row.get('normalized_address', 'N/A')[:50]}...")
                        print(f"      Extracted City: {row['extracted_city']} | "
                              f"Neighborhood City: {row['neighborhood_city']}")
                        print(f"      Neighborhood: {row['extracted_neighborhood']}")
                        print(f"      Confidence: {row.get('neighborhood_confidence', 'N/A')}")
            
            # Check district consistency
            if 'neighborhood_district' in results_df.columns:
                district_matches = complete_extractions[
                    complete_extractions['extracted_district'] == complete_extractions['neighborhood_district']
                ]
                print(f"District-consistent extractions: {len(district_matches)} ({len(district_matches)/len(complete_extractions)*100:.1f}%)")
                
                # Show district mismatches
                district_mismatches = complete_extractions[
                    complete_extractions['extracted_district'] != complete_extractions['neighborhood_district']
                ]
                if len(district_mismatches) > 0:
                    print(f"District mismatches: {len(district_mismatches)}")
        
        # Show confidence distribution
        if 'neighborhood_confidence' in results_df.columns:
            print(f"\nConfidence Analysis:")
            confidence_counts = results_df['neighborhood_confidence'].value_counts()
            total_with_neighborhoods = results_df['extracted_neighborhood'].notna().sum()
            
            for confidence, count in confidence_counts.items():
                if confidence != 'none':
                    percentage = count / total_with_neighborhoods * 100 if total_with_neighborhoods > 0 else 0
                    print(f"  {confidence}: {count} ({percentage:.1f}%)")
        
        # Show neighborhood type statistics
        if 'neighborhood_type' in results_df.columns:
            print(f"\nNeighborhood Types Found:")
            type_counts = results_df['neighborhood_type'].value_counts()
            for ntype, count in type_counts.items():
                print(f"  {ntype}: {count}")
        
        # Identify potential data quality issues
        print(f"\nData Quality Issues:")
        if 'neighborhood_confidence' in results_df.columns:
            mismatches = results_df[results_df['neighborhood_confidence'] == 'mismatch']
            if len(mismatches) > 0:
                print(f"  Found {len(mismatches)} neighborhoods with context mismatches")
                print("  These might indicate:")
                print("    - Duplicate neighborhood names across different cities")
                print("    - Errors in the source data")
                print("    - Issues with city/district extraction")
                
                # Show some examples
                print(f"  Examples of mismatches:")
                for i, (_, row) in enumerate(mismatches.head(3).iterrows()):
                    print(f"    {i+1}. {row.get('extracted_neighborhood', 'N/A')}: "
                          f"Expected {row.get('extracted_city', 'N/A')}/{row.get('extracted_district', 'N/A')}, "
                          f"Found in {row.get('neighborhood_city', 'N/A')}/{row.get('neighborhood_district', 'N/A')}")
        
    except Exception as e:
        print(f"Error in main execution: {e}")


if __name__ == "__main__":
    main()