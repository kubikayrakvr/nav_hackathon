import pandas as pd
import json
import re
from typing import Dict, List, Optional, Tuple, Set
from tqdm import tqdm
import numpy as np

tqdm.pandas()

class TurkishBuildingExtractor:
    def __init__(self):
        """Initialize the building extractor for Turkish addresses."""
        
        # Building type indicators with their normalized forms
        self.building_types = {
            # Apartment buildings
            'apartmani': 'apartman',
            'apartman': 'apartman',
            'apt': 'apartman',
            'apartmanlari': 'apartman',
            
            # Sites and complexes
            'sitesi': 'site',
            'site': 'site',
            'konutlari': 'konut',
            'konut': 'konut',
            'residansi': 'residans',
            'residans': 'residans',
            'villalari': 'villa',
            'villa': 'villa',
            
            # Commercial buildings
            'plazasi': 'plaza',
            'plaza': 'plaza',
            'ishani': 'is merkezi',
            'is merkezi': 'is merkezi',
            'is hani': 'is merkezi',
            'merkezi': 'merkez',
            'merkez': 'merkez',
            'avm': 'alisveris merkezi',
            'alisveris merkezi': 'alisveris merkezi',
            'pasaji': 'pasaj',
            'pasaj': 'pasaj',
            'carsisi': 'carsi',
            'carsi': 'carsi',
            
            # Educational buildings
            'okulu': 'okul',
            'okul': 'okul',
            'lisesi': 'lise',
            'lise': 'lise',
            'universitesi': 'universite',
            'universite': 'universite',
            'fakultesi': 'fakulte',
            'fakulte': 'fakulte',
            'enstitusu': 'enstitu',
            'enstitu': 'enstitu',
            'kursu': 'kurs',
            'kurs': 'kurs',
            'akademisi': 'akademi',
            'akademi': 'akademi',
            
            # Healthcare buildings
            'hastanesi': 'hastane',
            'hastane': 'hastane',
            'klinigi': 'klinik',
            'klinik': 'klinik',
            'saglik merkezi': 'saglik merkezi',
            'saglik ocagi': 'saglik ocagi',
            'dispanseri': 'dispanser',
            'dispanser': 'dispanser',
            
            # Government buildings
            'belediyesi': 'belediye',
            'belediye': 'belediye',
            'mudur': 'mudur',
            'muduru': 'mudur',
            'valilik': 'valilik',
            'kaymakamligi': 'kaymakamlık',
            'kaymakamlık': 'kaymakamlık',
            'emniyet': 'emniyet',
            'emniyet mudurlugu': 'emniyet',
            
            # Hotels and tourism
            'oteli': 'otel',
            'otel': 'otel',
            'motel': 'motel',
            'pension': 'pension',
            'pansiyon': 'pansiyon',
            
            # Religious buildings
            'camii': 'cami',
            'cami': 'cami',
            'mescidi': 'mescit',
            'mescit': 'mescit',
            'kilise': 'kilise',
            'sinagog': 'sinagog',
            
            # Sports and recreation
            'stadyumu': 'stadyum',
            'stadyum': 'stadyum',
            'spor kompleksi': 'spor kompleksi',
            'spor salonu': 'spor salonu',
            'yuzme havuzu': 'yuzme havuzu',
            
            # Cultural buildings
            'kultur merkezi': 'kultur merkezi',
            'sanat merkezi': 'sanat merkezi',
            'muzesi': 'muze',
            'muze': 'muze',
            'kutuphanesi': 'kutuphane',
            'kutuphane': 'kutuphane',
            'tiyatrosu': 'tiyatro',
            'tiyatro': 'tiyatro',
            'sineması': 'sinema',
            'sinema': 'sinema',
            
            # Industrial/Warehouse
            'fabrikasi': 'fabrika',
            'fabrika': 'fabrika',
            'imalathane': 'imalathane',
            'depo': 'depo',
            'antrepo': 'antrepo',
        }
        
        # Building structural information patterns
        self.structural_patterns = {
            # Floor information
            'kat': r'(\d+)\s*(?:\.|\s)*(?:kat|k)\b',
            'zemin_kat': r'(?:zemin|z)\s*(?:kat|k)\b',
            'bodrum_kat': r'(?:bodrum|b)\s*(?:kat|k)\b',
            'cati_kati': r'(?:cati|c)\s*(?:kati|k)\b',
            
            # Apartment/Unit number
            'daire': r'(?:daire|d|da|dr)\s*(?:no|numara|:)?\s*(\d+|[a-z])\b',
            
            # Building number
            'numara': r'(?:no|numara|num)\s*(?::)?\s*(\d+(?:[a-z]|/\d+)?)\b',
            
            # Block information
            'blok': r'([a-z]|[a-z]\d*|\d*[a-z])\s*(?:blok|blk|b)\b',
            
            # Other structural info
            'kapi': r'(?:kapi|kapı)\s*(?:no|numara|:)?\s*(\d+|[a-z])\b',
        }
        
        # Words that should NOT be considered building names
        self.exclude_words = {
            # Administrative divisions
            'mahallesi', 'mahalle', 'mah', 'mh', 
            'koyu', 'koy', 'ky',
            'beldesi', 'belde', 'bel',
            'ilcesi', 'ilce', 'ilçe',
            'ili', 'il',
            
            # Street types
            'sokagi', 'sokak', 'sk', 'sok',
            'caddesi', 'cadde', 'cd', 'cad',
            'bulvari', 'bulvar', 'blv', 'bul',
            'meydani', 'meydan', 'meyd',
            'yolu', 'yol',
            
            # Generic terms
            'merkez', 'center', 'orta', 'yeni', 'eski', 'buyuk', 'kucuk',
            'ust', 'alt', 'on', 'arka', 'yan', 'ic', 'dis',
            
            # Numbers as standalone
            'bir', 'iki', 'uc', 'dort', 'bes', 'alti', 'yedi', 'sekiz', 'dokuz', 'on'
        }
        
        # Common building name prefixes that might help with validation
        self.common_building_prefixes = {
            'ataturk', 'fatih', 'sultan', 'cumhuriyet', 'istiklal', 'inonu', 
            'baris', 'zafer', 'gazi', 'sehit', 'yildiz', 'guney', 'kuzey',
            'dogu', 'bati', 'merkez', 'modern', 'lux', 'premium', 'royal',
            'park', 'garden', 'city', 'tower'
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
        
        # Remove extra spaces but keep some punctuation for structural info
        address = re.sub(r'[^\w\s\d:/.,-]', ' ', address)
        address = re.sub(r'\s+', ' ', address).strip()
        
        return address
    
    def extract_building_info(self, normalized_address: str) -> Tuple[Optional[str], Optional[str], Dict[str, str]]:
        """Extract building name, type, and structural information from normalized address."""
        if not normalized_address:
            return None, None, {}
        
        address = self._clean_address(normalized_address)
        words = address.split()
        
        building_name = None
        building_type = None
        structural_info = {}
        
        # Extract structural information first
        structural_info = self._extract_structural_info(address)
        
        # Look for building type indicators
        for i, word in enumerate(words):
            if word in self.building_types:
                building_type = self.building_types[word]
                
                # Try to extract building name (words before the building type)
                patterns_to_try = [
                    # Pattern 1: Multiple words before building type
                    (max(0, i-3), i),  # Look back 3 words
                    (max(0, i-2), i),  # Look back 2 words
                    # Pattern 2: Single word before building type
                    (i-1, i) if i > 0 else (0, 0),
                ]
                
                for start, end in patterns_to_try:
                    if start >= end:
                        continue
                        
                    building_name_candidate = " ".join(words[start:end])
                    
                    # Validate the candidate
                    if self._is_valid_building_name(building_name_candidate):
                        building_name = building_name_candidate
                        break
                
                if building_name:
                    break
        
        # Additional patterns for buildings without explicit type indicators
        if not building_name or not building_type:
            # Look for common patterns like "X Apartmani", "Y Plaza", etc.
            building_patterns = [
                r'(\w+(?:\s+\w+)*)\s+(apartmani|apartman|apt|sitesi|site|plazasi|plaza)',
                r'(\w+(?:\s+\w+)*)\s+(okulu|okul|hastanesi|hastane|oteli|otel)',
                r'(\w+(?:\s+\w+)*)\s+(camii|cami|merkezi|merkez)',
                r'(\w+(?:\s+\w+)*)\s+(avm|pasaji|pasaj|carsisi|carsi)',
                r'(\w+(?:\s+\w+)*)\s+(universitesi|universite|fakultesi|fakulte)'
            ]
            
            for pattern in building_patterns:
                match = re.search(pattern, address)
                if match:
                    candidate_name = match.group(1).strip()
                    type_word = match.group(2)
                    candidate_type = self.building_types.get(type_word, type_word)
                    
                    if self._is_valid_building_name(candidate_name):
                        building_name = candidate_name
                        building_type = candidate_type
                        break
        
        return building_name, building_type, structural_info
    
    def _extract_structural_info(self, address: str) -> Dict[str, str]:
        """Extract structural information like floor, apartment number, etc."""
        structural_info = {}
        
        for info_type, pattern in self.structural_patterns.items():
            match = re.search(pattern, address, re.IGNORECASE)
            if match:
                if info_type == 'zemin_kat':
                    structural_info['kat'] = 'zemin'
                elif info_type == 'bodrum_kat':
                    structural_info['kat'] = 'bodrum'
                elif info_type == 'cati_kati':
                    structural_info['kat'] = 'cati'
                elif info_type in ['daire_alt', 'numara_alt', 'blok_alt', 'kapi_alt']:
                    # Alternative patterns where number comes before keyword
                    base_type = info_type.replace('_alt', '')
                    structural_info[base_type] = match.group(1)
                else:
                    structural_info[info_type] = match.group(1)
        
        return structural_info
    
    def _is_valid_building_name(self, candidate: str) -> bool:
        """Validate if a candidate string is likely a building name."""
        if not candidate:
            return False
        
        # Check if it's too short
        if len(candidate) < 2:
            return False
        
        # Check if it's in exclude list
        candidate_words = candidate.split()
        for word in candidate_words:
            if word in self.exclude_words:
                return False
        
        # Check if it's only numbers (unless it's a reasonable building number)
        if candidate.isdigit():
            num = int(candidate)
            # Building names that are just numbers should be reasonable (1-999)
            if num < 1 or num > 999:
                return False
        
        # Check if it contains common building prefixes
        first_word = candidate_words[0] if candidate_words else ""
        if first_word in self.common_building_prefixes:
            return True
        
        # Accept candidates that are not purely numeric and not in exclude list
        return not (len(candidate_words) == 1 and candidate_words[0].isdigit() and len(candidate_words[0]) > 3)
    
    def process_addresses(self, input_file: str, address_column: str = 'address',
                         normalized_column: str = 'normalized_address',
                         output_file: str = 'addresses_with_buildings.csv') -> pd.DataFrame:
        """Process addresses from CSV file to extract building information."""
        try:
            # Read the input CSV
            df = pd.read_csv(input_file, encoding='utf-8')
            print(f"Loaded {len(df)} addresses from {input_file}")
            
            # Check if required columns exist
            if normalized_column not in df.columns:
                print(f"Error: Required normalized address column '{normalized_column}' not found")
                print(f"Available columns: {list(df.columns)}")
                raise ValueError(f"Missing required column: {normalized_column}")
            
            print("Extracting building information...")
            
            df[normalized_column] = df[normalized_column].fillna("").astype(str)
            
            # Extract building information
            building_names = []
            building_types = []
            structural_infos = []
            
            for _, row in tqdm(df.iterrows(), total=len(df), desc="Processing"):
                building_name, building_type, structural_info = self.extract_building_info(row[normalized_column])
                building_names.append(building_name)
                building_types.append(building_type)
                structural_infos.append(structural_info)
            
            # Add results to dataframe
            df['building_name'] = building_names
            df['building_type'] = building_types
            
            # Add structural information as separate columns
            structural_columns = ['kat', 'daire', 'numara', 'blok', 'kapi']
            for col in structural_columns:
                df[f'building_{col}'] = [info.get(col, None) for info in structural_infos]
            
            # Statistics
            total_addresses = len(df)
            building_extracted_count = df['building_name'].notna().sum()
            structural_info_count = sum(1 for info in structural_infos if any(info.values()))
            
            print(f"\nProcessing Results:")
            print(f"Total addresses: {total_addresses}")
            print(f"Building names extracted: {building_extracted_count}")
            print(f"Building extraction rate: {building_extracted_count/total_addresses*100:.1f}%")
            print(f"Addresses with structural info: {structural_info_count}")
            print(f"Structural info extraction rate: {structural_info_count/total_addresses*100:.1f}%")
            
            # Show building types distribution
            if building_extracted_count > 0:
                type_dist = df['building_type'].value_counts()
                print(f"\nBuilding types distribution:")
                for btype, count in type_dist.head(10).items():
                    print(f"  {btype}: {count}")
            
            # Show structural info distribution
            print(f"\nStructural information distribution:")
            for col in structural_columns:
                count = df[f'building_{col}'].notna().sum()
                if count > 0:
                    print(f"  {col}: {count} addresses")
            
            # Save results
            df.to_csv(output_file, index=False, encoding='utf-8')
            print(f"\nResults saved to {output_file}")
            
            return df
            
        except Exception as e:
            print(f"Error processing addresses: {e}")
            raise


def main():
    """Main function to run the building extraction tool."""
    # Initialize the extractor
    extractor = TurkishBuildingExtractor()
    
    # Example usage - you can change this to your input file
    input_file = "test_addresses_with_streets.csv"  # Input file with addresses
    
    try:
        # Process addresses
        results_df = extractor.process_addresses(
            input_file,
            normalized_column='normalized_address',
            output_file='test_addresses_with_buildings.csv'
        )
        
        # Display sample results
        print("\nSample Results:")
        print("=" * 80)
        sample_size = min(10, len(results_df))
        sample_df = results_df.head(sample_size)
        
        for i, row in sample_df.iterrows():
            print(f"\nOriginal: {row.get('address', 'N/A')[:60]}...")
            print(f"Normalized: {row.get('normalized_address', 'N/A')[:60]}...")
            print(f"Building: {row.get('building_name', 'Not found')}")
            print(f"Building Type: {row.get('building_type', 'N/A')}")
            
            # Show structural info
            structural = []
            for col in ['kat', 'daire', 'numara', 'blok', 'kapi']:
                value = row.get(f'building_{col}')
                if value:
                    structural.append(f"{col}: {value}")
            
            if structural:
                print(f"Structural Info: {', '.join(structural)}")
            else:
                print("Structural Info: None found")
            
            print("-" * 40)
        
        # Show statistics
        building_extracted = results_df['building_name'].notna().sum()
        print(f"\nExtraction Statistics:")
        print(f"Total addresses processed: {len(results_df)}")
        print(f"Buildings successfully extracted: {building_extracted}")
        print(f"Success rate: {building_extracted/len(results_df)*100:.1f}%")
        
        # Show most common building types
        if building_extracted > 0:
            print(f"\nMost common building types:")
            type_counts = results_df['building_type'].value_counts().head(10)
            for btype, count in type_counts.items():
                print(f"  {btype}: {count}")
                
        # Show some examples of extracted buildings
        if building_extracted > 0:
            print(f"\nSample extracted buildings:")
            building_examples = results_df[results_df['building_name'].notna()].head(5)
            for i, row in building_examples.iterrows():
                print(f"  {row['building_name']} ({row.get('building_type', 'unknown')})")
            
    except Exception as e:
        print(f"Error in main execution: {e}")


if __name__ == "__main__":
    main()