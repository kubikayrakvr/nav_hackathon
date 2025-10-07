import pandas as pd
import numpy as np
import gc
from tqdm import tqdm
import warnings
from collections import Counter, defaultdict
import multiprocessing as mp
import pickle
import os
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import time
warnings.filterwarnings('ignore')

print("📦 Import tamamlandı")

# Memory optimization and performance settings
pd.options.mode.chained_assignment = None
NUM_CORES = mp.cpu_count()
print(f"🔧 Kullanılabilir CPU çekirdek sayısı: {NUM_CORES}")

# Load pre-normalized data
print("📊 Önceden normalize edilmiş veriler yükleniyor...")

try:
    # Load train data with normalized addresses
    train_data = pd.read_csv("train_normalized_improved.csv", dtype={'address': 'string', 'normalized': 'string', 'label': 'int32'})
    print(f"✓ Train verisi yüklendi: {len(train_data):,} kayıt")
    
    # Check if normalized column exists, if not create it from address
    if 'normalized' not in train_data.columns:
        print("⚠️ Normalized sütunu bulunamadı, address sütunu kullanılacak")
        train_data['normalized'] = train_data['address'].fillna('')
    
except FileNotFoundError:
    print("❌ preexisting_data/train.csv bulunamadı")
    exit(1)

try:
    # Load test data with normalized addresses - preserve all columns including ID
    test_data = pd.read_csv("test_normalized_improved.csv", dtype={'address': 'string', 'normalized': 'string'})
    print(f"✓ Test verisi yüklendi: {len(test_data):,} kayıt")
    
    # Check if ID column exists
    id_column = None
    possible_id_columns = ['id', 'ID', 'Id', 'index', 'Index']
    for col in possible_id_columns:
        if col in test_data.columns:
            id_column = col
            print(f"✓ ID sütunu bulundu: {id_column}")
            break
    
    if id_column is None:
        print("⚠️ ID sütunu bulunamadı, index kullanılacak")
        test_data.reset_index(inplace=True)
        id_column = 'index'
    
    # Check if normalized column exists, if not create it from address
    if 'normalized' not in test_data.columns:
        print("⚠️ Test verisinde normalized sütunu bulunamadı, address sütunu kullanılacak")
        test_data['normalized'] = test_data['address'].fillna('')
    
except FileNotFoundError:
    print("❌ train_test.csv bulunamadı")
    test_data = None

# Clean normalized data - remove empty or invalid entries
print("🧹 Normalize edilmiş veri temizleniyor...")
initial_train_count = len(train_data)
train_data = train_data.dropna(subset=['normalized'])
train_data = train_data[train_data['normalized'].str.strip() != '']
print(f"✓ Train veri temizlendi: {initial_train_count:,} -> {len(train_data):,} kayıt")

if test_data is not None:
    initial_test_count = len(test_data)
    # Keep rows even if normalized is empty, but mark them for special handling
    test_data = test_data.copy()
    test_data['normalized'] = test_data['normalized'].fillna('')
    print(f"✓ Test veri hazırlandı: {len(test_data):,} kayıt")

# Build word frequency dictionary from normalized addresses
print("📊 Normalize edilmiş adreslerden kelime frekansları hesaplanıyor...")
BATCH_SIZE = 5000

def count_words_batch(normalized_addresses):
    """Count words in a batch of normalized addresses"""
    word_counts = Counter()
    for addr in normalized_addresses:
        if pd.notna(addr) and addr.strip():
            word_counts.update(str(addr).split())
    return word_counts

# Process train data in batches
train_normalized = train_data['normalized'].fillna('').tolist()
address_batches = [train_normalized[i:i+BATCH_SIZE] for i in range(0, len(train_normalized), BATCH_SIZE)]

train_word_counts = Counter()
if NUM_CORES > 1:
    print(f"🚀 {NUM_CORES} çekirdek ile paralel kelime sayımı...")
    with ProcessPoolExecutor(max_workers=min(NUM_CORES, 8)) as executor:
        batch_counters = list(tqdm(
            executor.map(count_words_batch, address_batches),
            total=len(address_batches),
            desc="Kelime toplama (paralel)"
        ))
    
    for counter in batch_counters:
        train_word_counts.update(counter)
else:
    for batch in tqdm(address_batches, desc="Kelime toplama (sıralı)"):
        batch_counter = count_words_batch(batch)
        train_word_counts.update(batch_counter)

print(f"📈 Toplam benzersiz kelime sayısı: {len(train_word_counts)}")
del address_batches, train_normalized
gc.collect()

# Build address-to-label mapping
print("📊 Adres-etiket eşleştirmeleri oluşturuluyor...")
label_to_addresses = defaultdict(list)
address_to_label = {}

for _, row in tqdm(train_data.iterrows(), total=len(train_data), desc="📋 Eşleştirme"):
    normalized_addr = str(row['normalized']).strip()
    if normalized_addr:  # Skip empty normalized addresses
        label = row['label']
        label_to_addresses[label].append(normalized_addr)
        address_to_label[normalized_addr] = label

# Remove duplicates within each label
for label in label_to_addresses:
    label_to_addresses[label] = list(set(label_to_addresses[label]))

train_addresses = list(address_to_label.keys())
print(f"✓ Eşsiz normalleştirilmiş adresler: {len(train_addresses):,}")

# Advanced matching with machine learning models
try:
    from sentence_transformers import SentenceTransformer, util
    import torch
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    from rapidfuzz import process, fuzz
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"⚡ Kullanılan cihaz: {device}")
    
    print("🤖 Optimize edilmiş modeller yükleniyor...")
    model_name1 = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
    model_name2 = 'sentence-transformers/all-MiniLM-L6-v2'
    
    model1 = SentenceTransformer(model_name1, device=device)
    model2 = SentenceTransformer(model_name2, device=device)
    
    # Smart sampling for large datasets
    if len(train_addresses) > 30000:
        print("🎯 Stratified akıllı örnekleme yapılıyor...")
        unique_labels = list(label_to_addresses.keys())
        max_samples_per_label = max(10, min(50, 30000 // len(unique_labels)))
        
        sampled_addresses = []
        for label in tqdm(unique_labels, desc="📈 Stratified örnekleme"):
            addresses = label_to_addresses[label]
            sample_size = min(len(addresses), max_samples_per_label)
            if len(addresses) > sample_size:
                step = len(addresses) // sample_size
                sampled = [addresses[i] for i in range(0, len(addresses), step)][:sample_size]
            else:
                sampled = addresses
            sampled_addresses.extend(sampled)
        
        train_addresses_sample = list(set(sampled_addresses))
        print(f"✓ Stratified örnek boyutu: {len(train_addresses_sample):,}")
    else:
        train_addresses_sample = train_addresses
    
    # Sort by length for optimal batching
    print("📏 Uzunluk bazlı batching için adresler sıralanıyor...")
    train_addresses_sample.sort(key=len)
    
    # Encode addresses
    print("🔤 Optimize edilmiş çoklu model kodlaması...")
    batch_size = 128 if device == 'cuda' else 32
    
    print("🧠 Model 1 kodlama...")
    embeddings1 = model1.encode(
        train_addresses_sample, 
        convert_to_tensor=True, 
        device=device,
        batch_size=batch_size, 
        show_progress_bar=True,
        normalize_embeddings=True
    )
    
    print("🧠 Model 2 kodlama...")
    embeddings2 = model2.encode(
        train_addresses_sample, 
        convert_to_tensor=True, 
        device=device,
        batch_size=batch_size, 
        show_progress_bar=True,
        normalize_embeddings=True
    )
    
    # Enhanced TF-IDF
    print("📊 Gelişmiş TF-IDF matrisi oluşturuluyor...")
    tfidf_vectorizer = TfidfVectorizer(
        analyzer='char_wb',
        ngram_range=(2, 6),
        min_df=2,
        max_df=0.8,
        max_features=20000,
        sublinear_tf=True,
        norm='l2'
    )
    
    tfidf_matrix = tfidf_vectorizer.fit_transform(train_addresses_sample)
    
    def ensemble_match_optimized(test_address):
        """Optimized ensemble matching with confidence calibration"""
        
        # Exact match check
        if test_address in address_to_label:
            return address_to_label[test_address], 1.0, "exact"
        
        # Fast fuzzy pre-filtering
        quick_matches = process.extract(
            test_address, train_addresses_sample, 
            scorer=fuzz.ratio, limit=20, score_cutoff=70
        )
        
        if not quick_matches:
            return train_data['label'].mode()[0], 0.3, "fallback"
        
        # Get candidates
        candidate_addresses = [match[0] for match in quick_matches]
        candidate_indices = [train_addresses_sample.index(addr) for addr in candidate_addresses]
        
        # Encode test address
        query_embed1 = model1.encode(test_address, convert_to_tensor=True, device=device, normalize_embeddings=True)
        query_embed2 = model2.encode(test_address, convert_to_tensor=True, device=device, normalize_embeddings=True)
        
        # Get embeddings for candidates
        candidate_embeds1 = embeddings1[candidate_indices]
        candidate_embeds2 = embeddings2[candidate_indices]
        
        # Calculate similarities
        cos_scores1 = util.pytorch_cos_sim(query_embed1, candidate_embeds1)[0]
        cos_scores2 = util.pytorch_cos_sim(query_embed2, candidate_embeds2)[0]
        
        # TF-IDF similarity
        test_tfidf = tfidf_vectorizer.transform([test_address])
        candidate_tfidf = tfidf_matrix[candidate_indices]
        tfidf_scores = cosine_similarity(test_tfidf, candidate_tfidf).flatten()
        
        # Weighted ensemble scoring
        candidate_scores = defaultdict(list)
        
        for i, addr in enumerate(candidate_addresses):
            label = address_to_label[addr]
            
            semantic_score = (cos_scores1[i].item() * 0.4 + cos_scores2[i].item() * 0.3)
            fuzzy_score = quick_matches[i][1] / 100 * 0.2
            tfidf_score = tfidf_scores[i] * 0.1
            
            combined_score = semantic_score + fuzzy_score + tfidf_score
            candidate_scores[label].append(combined_score)
        
        # Get best label
        label_scores = {label: max(scores) for label, scores in candidate_scores.items()}
        
        if label_scores:
            best_label = max(label_scores.items(), key=lambda x: x[1])[0]
            best_score = max(label_scores.values())
            confidence = min(0.95, best_score * 1.2)
            
            if confidence > 0.5:
                return best_label, confidence, "ensemble"
        
        # Fallback
        if candidate_scores:
            fallback_label = max(candidate_scores.items(), key=lambda x: max(x[1]))[0]
            return fallback_label, 0.4, "fallback"
        
        return train_data['label'].mode()[0], 0.2, "fallback"
    
    # Perform matching on test data
    if test_data is not None:
        print("🚀 Optimize edilmiş ensemble eşleştirme...")
        
        predicted_labels = []
        confidence_scores = []
        match_types = []
        
        start_time = time.time()
        test_addresses = test_data['normalized'].fillna('').tolist()
        
        # Process in chunks
        chunk_size = 100
        for i in tqdm(range(0, len(test_addresses), chunk_size), desc="🔍 Adres eşleştirme"):
            chunk_end = min(i + chunk_size, len(test_addresses))
            chunk = test_addresses[i:chunk_end]
            
            for addr in chunk:
                addr = str(addr).strip()
                if addr:
                    label, confidence, match_type = ensemble_match_optimized(addr)
                else:
                    # Handle empty addresses
                    label = train_data['label'].mode()[0]
                    confidence = 0.1
                    match_type = "empty"
                
                predicted_labels.append(label)
                confidence_scores.append(confidence)
                match_types.append(match_type)
        
        end_time = time.time()
        processing_time = end_time - start_time
        
        test_data['label'] = predicted_labels
        test_data['confidence'] = confidence_scores
        test_data['match_type'] = match_types
        
        # Performance analysis
        print(f"\n⚡ İşlem süresi: {processing_time:.2f} saniye")
        print(f"🏃‍♂️ Saniyede işlenen adres: {len(test_addresses)/processing_time:.2f}")
        
        print("\n📊 Eşleştirme istatistikleri:")
        match_type_counts = pd.Series(match_types).value_counts()
        for match_type, count in match_type_counts.items():
            percentage = (count / len(match_types)) * 100
            print(f"  {match_type}: {count:,} adres ({percentage:.1f}%)")
        
        avg_confidence = np.mean(confidence_scores)
        print(f"📈 Ortalama güven skoru: {avg_confidence:.3f}")
        
        # Confidence distribution
        conf_bins = [0, 0.3, 0.5, 0.7, 0.9, 1.0]
        conf_labels = ['Çok Düşük (<0.3)', 'Düşük (0.3-0.5)', 'Orta (0.5-0.7)', 'Yüksek (0.7-0.9)', 'Çok Yüksek (>0.9)']
        conf_distribution = pd.cut(confidence_scores, bins=conf_bins, labels=conf_labels, include_lowest=True)
        print("\n🎯 Güven dağılımı:")
        for label, count in conf_distribution.value_counts().items():
            percentage = (count / len(confidence_scores)) * 100
            print(f"  {label}: {count:,} adres ({percentage:.1f}%)")
        
        # Save results - MODIFIED TO USE ID COLUMN INSTEAD OF ADDRESS
        print("\n💾 Sonuçlar kaydediliyor...")
        output_data = test_data[[id_column, 'label']].copy()
        # Rename id column to 'id' for standardization
        if id_column != 'id':
            output_data = output_data.rename(columns={id_column: 'id'})
        
        output_data.to_csv('labeled_test_v0.csv', index=False)
        print(f"✓ Sonuçlar labeled_test_v0.csv dosyasına kaydedildi (ID sütunu: {id_column})")
        print(f"  📄 Dosya formatı: {list(output_data.columns)}")
        
        # Save detailed results
        detailed_results = test_data.copy()
        detailed_results['processing_time'] = processing_time
        detailed_results['avg_confidence'] = avg_confidence
        detailed_results.to_csv('labeled_test_detailed_v0.csv', index=False)
        print("✓ Detaylı sonuçlar labeled_test_detailed_v0.csv dosyasına kaydedildi")

except ImportError as e:
    print(f"❌ Gerekli kütüphaneler bulunamadı: {e}")
    print("💡 Kurulum için: pip install sentence-transformers scikit-learn rapidfuzz torch")
    
    # Fallback to simple fuzzy matching
    print("🔄 Basit fuzzy matching ile devam ediliyor...")
    try:
        from rapidfuzz import process, fuzz
        
        if test_data is not None:
            predicted_labels = []
            confidence_scores = []
            match_types = []
            
            for _, row in tqdm(test_data.iterrows(), total=len(test_data), desc="🔍 Basit eşleştirme"):
                test_address = str(row['normalized']).strip()
                
                if test_address in address_to_label:
                    label = address_to_label[test_address]
                    confidence = 1.0
                    match_type = "exact"
                elif test_address:  # Only do fuzzy matching if address is not empty
                    matches = process.extract(test_address, train_addresses, scorer=fuzz.ratio, limit=1)
                    if matches and matches[0][1] > 80:
                        best_match = matches[0][0]
                        label = address_to_label[best_match]
                        confidence = matches[0][1] / 100
                        match_type = "fuzzy"
                    else:
                        label = train_data['label'].mode()[0]
                        confidence = 0.3
                        match_type = "fallback"
                else:
                    # Handle empty addresses
                    label = train_data['label'].mode()[0]
                    confidence = 0.1
                    match_type = "empty"
                
                predicted_labels.append(label)
                confidence_scores.append(confidence)
                match_types.append(match_type)
            
            test_data['label'] = predicted_labels
            test_data['confidence'] = confidence_scores
            test_data['match_type'] = match_types
            
            # Save results - MODIFIED TO USE ID COLUMN INSTEAD OF ADDRESS
            output_data = test_data[[id_column, 'label']].copy()
            # Rename id column to 'id' for standardization
            if id_column != 'id':
                output_data = output_data.rename(columns={id_column: 'id'})
            
            output_data.to_csv('labeled_test.csv', index=False)
            print(f"✓ Sonuçlar labeled_test.csv dosyasına kaydedildi (ID sütunu: {id_column})")
            print(f"  📄 Dosya formatı: {list(output_data.columns)}")
    
    except ImportError:
        print("❌ rapidfuzz kütüphanesi de bulunamadı")
        print("💡 Kurulum için: pip install rapidfuzz")

print("\n✅ İşlem tamamlandı!")

# Final cleanup and summary
gc.collect()

print("\n🎯 ÖNCEDEN NORMALİZE EDİLMİŞ VERİ KULLANIMI:")
print("=" * 50)
print("1. ✅ Normalizasyon atlama - Önceden işlenmiş veri kullanıldı")
print("2. ✅ Hızlı yükleme - Regex ve spell checking atlama")
print("3. ✅ Doğrudan eşleştirme - Normalize edilmiş adreslerle çalışma")
print("4. ✅ Paralel işleme - CPU çekirdeklerinin tamamı kullanılıyor")
print("5. ✅ Akıllı örnekleme - Stratified sampling")
print("6. ✅ GPU optimizasyonu - Büyük batch boyutları")
print("7. ✅ Enhanced ensemble - Çoklu model yaklaşımı")
print("8. ✅ ID tabanlı çıktı - Address yerine ID sütunu kullanılıyor")

print(f"\n📊 SONUÇ İSTATİSTİKLERİ:")
print(f"🖥️  Kullanılan CPU çekirdekleri: {NUM_CORES}")
print(f"📚 Kelime frekansı sözlüğü: {len(train_word_counts):,} kelime")
print(f"🏷️  Toplam etiket sayısı: {len(set(train_data['label'])):,}")
print(f"📍 Eşsiz normalize adres: {len(train_addresses):,}")

if test_data is not None and 'match_type' in test_data.columns:
    match_type_counts = test_data['match_type'].value_counts()
    exact_matches = match_type_counts.get("exact", 0)
    ensemble_matches = match_type_counts.get("ensemble", 0)
    fuzzy_matches = match_type_counts.get("fuzzy", 0)
    fallback_matches = match_type_counts.get("fallback", 0)
    empty_matches = match_type_counts.get("empty", 0)
    
    total_matches = len(test_data)
    
    print(f"\n🎯 EŞLEŞTİRME PERFORMANSI:")
    print(f"⚡ Tam eşleşme: {exact_matches:,} ({(exact_matches/total_matches*100):.1f}%)")
    if ensemble_matches > 0:
        print(f"🤖 Ensemble eşleşme: {ensemble_matches:,} ({(ensemble_matches/total_matches*100):.1f}%)")
    if fuzzy_matches > 0:
        print(f"🔤 Fuzzy eşleşme: {fuzzy_matches:,} ({(fuzzy_matches/total_matches*100):.1f}%)")
    print(f"🔄 Fallback: {fallback_matches:,} ({(fallback_matches/total_matches*100):.1f}%)")
    if empty_matches > 0:
        print(f"⚪ Boş adres: {empty_matches:,} ({(empty_matches/total_matches*100):.1f}%)")
    
    if 'confidence' in test_data.columns:
        avg_confidence = test_data['confidence'].mean()
        print(f"📈 Ortalama güven: {avg_confidence:.3f}")
        
        high_conf_count = sum(1 for c in test_data['confidence'] if c > 0.7)
        print(f"✨ Yüksek güven (>0.7): {high_conf_count:,} ({(high_conf_count/total_matches*100):.1f}%)")

    print(f"\n📄 ÇIKTI DOSYASI:")
    if id_column:
        print(f"🆔 ID sütunu kullanıldı: {id_column}")
        print(f"📋 Çıktı formatı: ['{id_column if id_column == 'id' else 'id'}', 'label']")

print("\n" + "="*50)