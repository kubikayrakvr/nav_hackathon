import pandas as pd
import json
import re
from typing import Dict, List, Optional, Tuple, Set
from tqdm import tqdm
import numpy as np

tqdm.pandas()

class TurkishNeighborhoodExtractor:
    def __init__(self, neighborhoods_file_path: str = "address_dataset/mahalleler.csv"):
        """Initialize the neighborhood extractor with both pattern matching and database fallback."""
        # Database-based neighborhood extraction (from first code)
        self.neighborhoods_df = None
        self.neighborhoods_list = []
        self.neighborhoods_variations = {}
        self.city_neighborhoods = {}
        self.district_neighborhoods = {}
        self.city_district_neighborhoods = {}
        self.neighborhood_to_context = {}
        self.neighborhood_to_all_contexts = {}
        
        # Pattern-based neighborhood extraction (from second code)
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
        
        # Initialize database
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
                print(f"Loading neighborhoods database from {file_path}...")
                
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
                    
                    # Handle compound names
                    if ',' in neighborhood_name:
                        parts = [part.strip() for part in neighborhood_name.split(',')]
                        main_name = parts[0]
                        sub_name = parts[1] if len(parts) > 1 else ""
                        
                        neighborhood_name = main_name
                        
                        if 'mevkii' in sub_name or 'mevki' in sub_name:
                            combined_name = f"{main_name} {sub_name}".strip()
                            if combined_name != neighborhood_name:
                                self._add_neighborhood_data(city, district, combined_name, neighborhood_type)
                    
                    # Skip if name is too generic or in exclude list
                    if (neighborhood_name in self.exclude_words or 
                        len(neighborhood_name) < 2 or
                        neighborhood_name.isdigit()):
                        continue
                    
                    # Add to data structures
                    self._add_neighborhood_data(city, district, neighborhood_name, neighborhood_type)
                
                self._create_neighborhood_variations()
                self._analyze_neighborhood_duplicates()
                
                print(f"Loaded {len(self.neighborhoods_list)} neighborhoods from database")
                print(f"Covering {len(self.city_neighborhoods)} cities")
                
            else:
                print(f"Warning: Required columns not found in {file_path}")
                print(f"Expected: {required_cols}. Found: {self.neighborhoods_df.columns.tolist()}")
                self._use_fallback_neighborhoods()
                
        except FileNotFoundError:
            print(f"Neighborhoods database file not found: {file_path}")
            print("Using minimal fallback neighborhood list...")
            self._use_fallback_neighborhoods()
        except Exception as e:
            print(f"Error loading neighborhoods database: {e}")
            self._use_fallback_neighborhoods()
    
    def _add_neighborhood_data(self, city: str, district: str, neighborhood: str, neighborhood_type: str):
        """Add neighborhood data to internal structures."""
        if neighborhood not in self.neighborhoods_list:
            self.neighborhoods_list.append(neighborhood)
        
        if neighborhood not in self.neighborhood_to_all_contexts:
            self.neighborhood_to_all_contexts[neighborhood] = []
        
        context = (city, district, neighborhood_type)
        if context not in self.neighborhood_to_all_contexts[neighborhood]:
            self.neighborhood_to_all_contexts[neighborhood].append(context)
        
        if neighborhood not in self.neighborhood_to_context:
            self.neighborhood_to_context[neighborhood] = context
        
        if city not in self.city_neighborhoods:
            self.city_neighborhoods[city] = []
        if neighborhood not in self.city_neighborhoods[city]:
            self.city_neighborhoods[city].append(neighborhood)
        
        city_district_key = (city, district)
        if city_district_key not in self.district_neighborhoods:
            self.district_neighborhoods[city_district_key] = []
        if neighborhood not in self.district_neighborhoods[city_district_key]:
            self.district_neighborhoods[city_district_key].append(neighborhood)
        
        if city not in self.city_district_neighborhoods:
            self.city_district_neighborhoods[city] = {}
        if district not in self.city_district_neighborhoods[city]:
            self.city_district_neighborhoods[city][district] = []
        if neighborhood not in self.city_district_neighborhoods[city][district]:
            self.city_district_neighborhoods[city][district].append(neighborhood)
    
    def _analyze_neighborhood_duplicates(self):
        """Analyze and report neighborhoods that appear in multiple locations."""
        duplicates = {name: contexts for name, contexts in self.neighborhood_to_all_contexts.items() 
                     if len(contexts) > 1}
        
        if duplicates:
            print(f"Found {len(duplicates)} neighborhoods that exist in multiple locations")
    
    def _use_fallback_neighborhoods(self):
        """Use a fallback list of common Turkish neighborhoods."""
        fallback_neighborhoods = {
            ('istanbul', 'kadikoy'): ['moda', 'fenerbahce', 'hasanpasa', 'caferaga', 'kozyatagi'],
            ('istanbul', 'besiktas'): ['levent', 'etiler', 'bebek', 'arnavutkoy', 'ortakoy'],
            ('istanbul', 'sisli'): ['mecidiyekoy', 'gayrettepe', 'kurtuluş', 'bomonti'],
            ('ankara', 'cankaya'): ['kizilay', 'kavaklidere', 'cebeci', 'asagi ayranci'],
            ('izmir', 'konak'): ['alsancak', 'pasaport', 'akdeniz', 'guzelyali'],
            ('izmir', 'bornova'): ['egitim', 'doganlar', 'kazimdirik'],
            ('izmir', 'cesme'): ['alacati'],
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
        print(f"Using minimal fallback with {len(self.neighborhoods_list)} neighborhoods")
    
    def _create_neighborhood_variations(self):
        """Create variations of neighborhood names."""
        self.neighborhoods_variations = {}
        
        for neighborhood in self.neighborhoods_list:
            if neighborhood not in self.neighborhoods_variations:
                self.neighborhoods_variations[neighborhood] = neighborhood
        
        for neighborhood in self.neighborhoods_list:
            words = neighborhood.split()
            
            if len(words) == 1 and len(neighborhood) > 4:
                if len(neighborhood) >= 6:
                    abbrev = neighborhood[:4]
                    if abbrev not in self.neighborhoods_variations and abbrev not in self.neighborhoods_list:
                        self.neighborhoods_variations[abbrev] = neighborhood
            
            elif len(words) > 1:
                first_word = words[0]
                if len(first_word) > 3 and first_word not in self.exclude_words:
                    if (first_word not in self.neighborhoods_variations and 
                        first_word not in self.neighborhoods_list):
                        self.neighborhoods_variations[first_word] = neighborhood
                
                last_word = words[-1]
                if (last_word != first_word and len(last_word) > 3 and 
                    last_word not in self.exclude_words):
                    if (last_word not in self.neighborhoods_variations and 
                        last_word not in self.neighborhoods_list):
                        self.neighborhoods_variations[last_word] = neighborhood
    
    def _get_neighborhoods_to_search(self, city: str = None, district: str = None) -> Set[str]:
        """Get the set of neighborhoods to search based on available context."""
        if city and district:
            city_district_key = (city, district)
            if city_district_key in self.district_neighborhoods:
                return set(self.district_neighborhoods[city_district_key])
            else:
                return set()
        
        if city:
            if city in self.city_neighborhoods:
                return set(self.city_neighborhoods[city])
            else:
                return set()
        
        return set(self.neighborhoods_list)
    
    def _find_best_neighborhood_match(self, neighborhood_candidate: str, extracted_city: str = None, 
                                    extracted_district: str = None) -> Optional[Tuple[str, str, str, str]]:
        """Find the best matching neighborhood considering context."""
        if neighborhood_candidate not in self.neighborhood_to_all_contexts:
            return None
        
        all_contexts = self.neighborhood_to_all_contexts[neighborhood_candidate]
        
        if len(all_contexts) == 1:
            city, district, ntype = all_contexts[0]
            return neighborhood_candidate, city, district, ntype
        
        best_match = None
        best_score = 0
        
        for city, district, ntype in all_contexts:
            score = 0
            
            if extracted_city and extracted_district:
                if city == extracted_city and district == extracted_district:
                    return neighborhood_candidate, city, district, ntype
                elif city == extracted_city:
                    score = 2
                elif district == extracted_district:
                    score = 1
            elif extracted_city and city == extracted_city:
                score = 2
            elif extracted_district and district == extracted_district:
                score = 1
            
            if score > best_score:
                best_score = score
                best_match = (neighborhood_candidate, city, district, ntype)
        
        if best_score > 0:
            return best_match
        
        if not extracted_city and not extracted_district:
            city, district, ntype = all_contexts[0]
            return neighborhood_candidate, city, district, ntype
        
        return None
    
    def _extract_with_database(self, normalized_address: str, extracted_city: str = None, 
                              extracted_district: str = None) -> Optional[Tuple[str, str, str, str]]:
        """Extract neighborhood using database lookup."""
        if not normalized_address:
            return None
        
        # Clean inputs
        clean_city = None
        clean_district = None
        
        if extracted_city and extracted_city.strip():
            clean_city = self._to_english_lowercase(extracted_city.strip())
        
        if extracted_district and extracted_district.strip():
            clean_district = self._to_english_lowercase(extracted_district.strip())
        
        # Get neighborhoods to search
        if clean_city and clean_district:
            neighborhoods_to_search = self._get_neighborhoods_to_search(clean_city, clean_district)
        elif clean_city:
            neighborhoods_to_search = self._get_neighborhoods_to_search(clean_city, None)
        else:
            neighborhoods_to_search = self._get_neighborhoods_to_search(None, None)
        
        if not neighborhoods_to_search:
            return None
        
        # Search for neighborhoods in the address
        words = normalized_address.split()
        
        # Check multi-word neighborhoods first
        for n in [4, 3, 2, 1]:
            for i in range(0, len(words) - n + 1):
                ngram = " ".join(words[i:i+n])
                
                if ngram in self.neighborhoods_variations:
                    neighborhood_candidate = self.neighborhoods_variations[ngram]
                    
                    if neighborhood_candidate not in neighborhoods_to_search:
                        continue
                    
                    # Context validation
                    next_word = words[i+n] if i+n < len(words) else None
                    prev_word = words[i-1] if i-1 >= 0 else None
                    
                    neighborhood_indicators = set(self.neighborhood_types.keys())
                    has_indicator = (next_word and next_word in neighborhood_indicators) or (prev_word and prev_word in neighborhood_indicators)
                    
                    if ngram in self.exclude_words:
                        continue
                    
                    if n == 1:
                        if len(ngram) < 4:
                            continue
                            
                        common_false_positives = {'merkez', 'center', 'orta', 'yeni', 'eski'}
                        if ngram in common_false_positives and not has_indicator:
                            continue
                    
                    match_result = self._find_best_neighborhood_match(
                        neighborhood_candidate, clean_city, clean_district
                    )
                    
                    if match_result:
                        return match_result
        
        return None
    
    def _extract_with_patterns(self, normalized_address: str) -> Tuple[Optional[str], Optional[str]]:
        """Extract neighborhood using pattern matching (from second implementation)."""
        if not normalized_address:
            return None, None
        
        address = self._clean_neighborhood_name(normalized_address)
        words = address.split()
        
        # Look for neighborhood type indicators
        for i, word in enumerate(words):
            if word in self.neighborhood_types:
                neighborhood_type = self.neighborhood_types[word]
                
                patterns_to_try = [
                    (max(0, i-3), i),
                    (max(0, i-2), i),
                    (i-1, i) if i > 0 else (0, 0),
                ]
                
                for start, end in patterns_to_try:
                    if start >= end:
                        continue
                        
                    neighborhood_name_candidate = " ".join(words[start:end])
                    
                    if len(neighborhood_name_candidate.strip()) < 2:
                        continue
                    
                    candidate_words = neighborhood_name_candidate.split()
                    if any(w in self.exclude_words for w in candidate_words):
                        continue
                        
                    if self._is_valid_neighborhood_name(neighborhood_name_candidate):
                        return neighborhood_name_candidate.strip(), neighborhood_type
        
        # Additional fallback patterns
        turkish_neighborhood_patterns = [
            r'(\w+(?:\s+\w+)*)\s+(mahallesi|mahalle|mah|mh)',
            r'(\w+(?:\s+\w+)*)\s+(koyu|koy|ky)',
            r'(\w+(?:\s+\w+)*)\s+(beldesi|belde|bel)',
            r'(\w+(?:\s+\w+)*)\s+(semti|semt)',
            r'(\w+(?:\s+\w+)*)\s+(bucagi|bucak)',
            r'(\w+(?:\s+\w+)*)\s+(kasabasi|kasaba)',
            r'(\w+(?:\s+\w+)*)\s+(mezrasi|mezra)',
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
        for i, word in enumerate(words):
            if word in self.common_neighborhood_patterns:
                potential_start = max(0, i-1)
                potential_end = min(len(words), i+3)
                
                for start in range(potential_start, i+1):
                    for end in range(i+1, potential_end+1):
                        if end > start:
                            candidate = " ".join(words[start:end])
                            if self._is_valid_neighborhood_name(candidate) and len(candidate) > 3:
                                return candidate.strip(), 'mahalle'
        
        return None, None
    
    def _is_valid_neighborhood_name(self, candidate: str) -> bool:
        """Validate if a candidate string is likely a neighborhood name."""
        if not candidate:
            return False
        
        candidate = candidate.strip()
        
        if len(candidate) < 2:
            return False
        
        if len(candidate) > 50:
            return False
        
        if candidate.isdigit():
            return False
        
        candidate_words = candidate.split()
        for word in candidate_words:
            if word in self.exclude_words:
                return False
        
        if not re.search(r'[a-zA-Z]', candidate):
            return False
        
        if len(candidate) < 3 and not any(word in self.common_neighborhood_patterns for word in candidate_words):
            return False
        
        has_common_pattern = any(pattern in candidate for pattern in self.common_neighborhood_patterns)
        
        if has_common_pattern or len(candidate) >= 4:
            return True
        
        return False
    
    def extract_neighborhood(self, normalized_address: str, extracted_city: str = None, 
                           extracted_district: str = None) -> Tuple[Optional[str], Optional[str], Optional[str], Optional[str], str]:
        """
        Extract neighborhood using database lookup first, then pattern matching as fallback.
        Returns: (neighborhood, city, district, type, extraction_method)
        """
        if not normalized_address:
            return None, None, None, None, 'none'
        
        # Method 1: Try database lookup first
        if self.neighborhoods_list:  # Only if database was loaded
            database_result = self._extract_with_database(normalized_address, extracted_city, extracted_district)
            if database_result:
                neighborhood, city, district, ntype = database_result
                return neighborhood, city, district, ntype, 'database'
        
        # Method 2: Fallback to pattern matching
        pattern_result = self._extract_with_patterns(normalized_address)
        if pattern_result[0]:  # If neighborhood found
            neighborhood_name, neighborhood_type = pattern_result
            # For pattern-based extraction, we don't have city/district context
            return neighborhood_name, None, None, neighborhood_type, 'pattern'
        
        return None, None, None, None, 'none'
    
    def process_addresses(self, input_file: str, address_column: str = 'address',
                         normalized_column: str = 'normalized_address',
                         city_column: str = 'extracted_city',
                         district_column: str = 'extracted_district',
                         output_file: str = 'addresses_with_neighborhoods.csv') -> pd.DataFrame:
        """Process addresses from CSV file to extract neighborhood information."""
        try:
            df = pd.read_csv(input_file, encoding='utf-8')
            print(f"Loaded {len(df)} addresses from {input_file}")
            
            if normalized_column not in df.columns:
                print(f"Warning: Normalized address column '{normalized_column}' not found")
                if address_column in df.columns:
                    print(f"Using original address column '{address_column}' instead")
                    normalized_column = address_column
                else:
                    raise ValueError(f"Neither '{normalized_column}' nor '{address_column}' columns found")
            
            has_city = city_column in df.columns
            has_district = district_column in df.columns
            
            if not has_city:
                print(f"Warning: City column '{city_column}' not found - will use pattern matching only")
            if not has_district:
                print(f"Warning: District column '{district_column}' not found - will use pattern matching only")
            
            print("Extracting neighborhoods...")
            df[normalized_column] = df[normalized_column].fillna("").astype(str)
            
            neighborhoods = []
            neighborhood_types = []
            neighborhood_cities = []
            neighborhood_districts = []
            extraction_methods = []
            match_confidence = []
            
            for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing"):
                city = None
                district = None
                
                if has_city and pd.notna(row[city_column]) and str(row[city_column]).strip():
                    city = str(row[city_column]).strip()
                
                if has_district and pd.notna(row[district_column]) and str(row[district_column]).strip():
                    district = str(row[district_column]).strip()
                
                neighborhood, n_city, n_district, n_type, method = self.extract_neighborhood(
                    row[normalized_column], city, district
                )
                
                neighborhoods.append(neighborhood)
                neighborhood_types.append(n_type)
                neighborhood_cities.append(n_city)
                neighborhood_districts.append(n_district)
                extraction_methods.append(method)
                
                # Calculate confidence
                confidence = "none"
                if pd.notna(neighborhood):
                    if method == "database":
                        if city and district and pd.notna(n_city) and pd.notna(n_district):
                            if n_city == self._to_english_lowercase(city) and n_district == self._to_english_lowercase(district):
                                confidence = "high"
                            elif n_city == self._to_english_lowercase(city):
                                confidence = "medium"
                            else:
                                confidence = "database_mismatch"
                        elif city and pd.notna(n_city):
                            if n_city == self._to_english_lowercase(city):
                                confidence = "medium"
                            else:
                                confidence = "database_mismatch"
                        elif not city and not district:
                            confidence = "database_global"
                        else:
                            confidence = "database_partial"
                    elif method == "pattern":
                        confidence = "pattern_based"
                
                match_confidence.append(confidence)
            
            df['extracted_neighborhood'] = neighborhoods
            df['neighborhood_type'] = neighborhood_types
            df['neighborhood_city'] = neighborhood_cities
            df['neighborhood_district'] = neighborhood_districts
            df['extraction_method'] = extraction_methods
            df['neighborhood_confidence'] = match_confidence
            
            # Statistics
            total_addresses = len(df)
            neighborhood_extracted_count = df['extracted_neighborhood'].notna().sum()
            
            print(f"\nProcessing Results:")
            print(f"Total addresses: {total_addresses}")
            print(f"Neighborhoods extracted: {neighborhood_extracted_count}")
            print(f"Neighborhood extraction rate: {neighborhood_extracted_count/total_addresses*100:.1f}%")
            
            # Method distribution
            if neighborhood_extracted_count > 0:
                method_dist = df['extraction_method'].value_counts()
                print(f"\nExtraction method distribution:")
                for method, count in method_dist.items():
                    if method != 'none':
                        print(f"  {method}: {count}")
                
                confidence_dist = df['neighborhood_confidence'].value_counts()
                print(f"\nConfidence distribution:")
                for conf, count in confidence_dist.items():
                    if conf != 'none':
                        print(f"  {conf}: {count}")
            
            # Show top neighborhoods found
            if neighborhood_extracted_count > 0:
                top_neighborhoods = df['extracted_neighborhood'].value_counts().head(10)
                print(f"\nTop 10 neighborhoods found:")
                for neighborhood, count in top_neighborhoods.items():
                    print(f"  {neighborhood}: {count}")
            
            # Show neighborhood types distribution
            if neighborhood_extracted_count > 0:
                type_dist = df['neighborhood_type'].value_counts()
                print(f"\nNeighborhood types distribution:")
                for ntype, count in type_dist.items():
                    print(f"  {ntype}: {count}")
            
            # Save results
            df.to_csv(output_file, index=False, encoding='utf-8')
            print(f"\nResults saved to {output_file}")
            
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
                "extraction_methods": df['extraction_method'].value_counts().to_dict() if 'extraction_method' in df.columns else {},
                "confidence_distribution": df['neighborhood_confidence'].value_counts().to_dict() if 'neighborhood_confidence' in df.columns else {},
                "extracted_neighborhoods": df['extracted_neighborhood'].value_counts().to_dict(),
                "neighborhood_types": df['neighborhood_type'].value_counts().to_dict() if 'neighborhood_type' in df.columns else {},
                "neighborhoods_by_city": {},
                "neighborhoods_by_district": {},
                "validation_stats": {
                    "database_matches": len(df[df['extraction_method'] == 'database']) if 'extraction_method' in df.columns else 0,
                    "pattern_matches": len(df[df['extraction_method'] == 'pattern']) if 'extraction_method' in df.columns else 0,
                    "high_confidence": len(df[df['neighborhood_confidence'] == 'high']) if 'neighborhood_confidence' in df.columns else 0,
                    "medium_confidence": len(df[df['neighborhood_confidence'] == 'medium']) if 'neighborhood_confidence' in df.columns else 0,
                    "pattern_based": len(df[df['neighborhood_confidence'] == 'pattern_based']) if 'neighborhood_confidence' in df.columns else 0,
                    "database_mismatches": len(df[df['neighborhood_confidence'] == 'database_mismatch']) if 'neighborhood_confidence' in df.columns else 0,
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
    """Main function to run the enhanced neighborhood extraction tool."""
    # Initialize the extractor with database
    extractor = TurkishNeighborhoodExtractor("address_dataset/mahalleler.csv")
    
    # Example usage
    input_file = "train_addresses_with_districts.csv"
    
    try:
        # Process addresses with both database and pattern matching
        results_df = extractor.process_addresses(
            input_file,
            address_column='address',
            normalized_column='normalized_address',
            city_column='extracted_city',
            district_column='extracted_district',
            output_file='train_addresses_with_neighborhoods.csv'
        )
        
        # Save detailed results
        extractor.save_results(results_df, "train_addresses_with_neighborhoods")
        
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
            print(f"Extraction Method: {row.get('extraction_method', 'N/A')}")
            print(f"Confidence: {row.get('neighborhood_confidence', 'N/A')}")
        
        # Enhanced validation and comparison
        print("\n" + "="*60)
        print("ENHANCED EXTRACTION RESULTS:")
        print("="*60)
        
        total_extracted = results_df['extracted_neighborhood'].notna().sum()
        if total_extracted > 0:
            # Method comparison
            method_counts = results_df['extraction_method'].value_counts()
            print(f"Extraction method breakdown:")
            for method, count in method_counts.items():
                if method != 'none':
                    percentage = count / total_extracted * 100
                    print(f"  {method}: {count} ({percentage:.1f}%)")
            
            # Database vs Pattern comparison
            database_matches = len(results_df[results_df['extraction_method'] == 'database'])
            pattern_matches = len(results_df[results_df['extraction_method'] == 'pattern'])
            
            print(f"\nDatabase lookup success: {database_matches}")
            print(f"Pattern matching fallback: {pattern_matches}")
            
            if database_matches > 0:
                print(f"Database effectiveness: {database_matches/total_extracted*100:.1f}%")
            
            if pattern_matches > 0:
                print(f"Pattern fallback contribution: {pattern_matches/total_extracted*100:.1f}%")
            
            # Quality assessment
            confidence_counts = results_df['neighborhood_confidence'].value_counts()
            print(f"\nQuality assessment:")
            high_quality = confidence_counts.get('high', 0) + confidence_counts.get('medium', 0)
            pattern_quality = confidence_counts.get('pattern_based', 0)
            
            print(f"  High quality (database with context): {high_quality}")
            print(f"  Pattern-based (no context validation): {pattern_quality}")
            
            if total_extracted > 0:
                print(f"  Overall quality score: {high_quality/total_extracted*100:.1f}%")
        
        # Show examples of each extraction method
        database_examples = results_df[results_df['extraction_method'] == 'database'].head(3)
        pattern_examples = results_df[results_df['extraction_method'] == 'pattern'].head(3)
        
        if len(database_examples) > 0:
            print(f"\nDatabase extraction examples:")
            for i, (_, row) in enumerate(database_examples.iterrows()):
                print(f"  {i+1}. {row['extracted_neighborhood']} ({row['neighborhood_city']}/{row['neighborhood_district']})")
                print(f"     From: {row['normalized_address'][:50]}...")
        
        if len(pattern_examples) > 0:
            print(f"\nPattern-based extraction examples:")
            for i, (_, row) in enumerate(pattern_examples.iterrows()):
                print(f"  {i+1}. {row['extracted_neighborhood']} (type: {row['neighborhood_type']})")
                print(f"     From: {row['normalized_address'][:50]}...")
        
        print(f"\nFinal Summary:")
        print(f"Total addresses processed: {len(results_df)}")
        print(f"Successfully extracted neighborhoods: {total_extracted}")
        print(f"Overall success rate: {total_extracted/len(results_df)*100:.1f}%")
        
    except FileNotFoundError:
        print(f"Error: Input file '{input_file}' not found.")
        print("Please make sure the file exists and update the 'input_file' variable.")
    except Exception as e:
        print(f"Error in main execution: {e}")


if __name__ == "__main__":
    main()