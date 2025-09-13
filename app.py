import streamlit as st
import torch
from PIL import Image
import os
import zipfile
import tempfile
from pathlib import Path
import pandas as pd
from datetime import datetime
from model import load_model, predict_image
from batch_processor import BatchProcessor

# Page configuration
st.set_page_config(
    page_title="inDrive Car Condition Classifier",
    page_icon="🚖",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for inDrive styling
st.markdown("""
<style>
.main-header {
    text-align: center;
    color: #FF6B35;
    font-size: 3rem;
    font-weight: bold;
    margin-bottom: 2rem;
}

.prediction-box {
    background-color: #f0f2f6;
    padding: 20px;
    border-radius: 10px;
    margin: 10px 0;
    border-left: 5px solid #FF6B35;
}

.confidence-bar {
    background-color: #e0e0e0;
    border-radius: 10px;
    overflow: hidden;
    height: 25px;
    margin-top: 5px;
}

.confidence-fill {
    height: 100%;
    background-color: #FF6B35;
    display: flex;
    align-items: center;
    justify-content: center;
    color: white;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def get_model():
    """Load and cache the model"""
    try:
        model = load_model('model.pth')
        return model, True
    except Exception as e:
        st.error(f"Ошибка загрузки модели: {e}")
        return None, False

def display_prediction_results(predictions):
    """Display prediction results in a nice format"""
    st.markdown("### 📊 Результаты анализа")
    
    # Cleanliness prediction
    cleanliness = predictions['cleanliness']
    st.markdown(f"""
    <div class="prediction-box">
        <h4>🧽 Чистота автомобиля</h4>
        <h3>{cleanliness['label']}</h3>
        <div class="confidence-bar">
            <div class="confidence-fill" style="width: {cleanliness['confidence']*100}%">
                {cleanliness['confidence']:.1%}
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Integrity prediction
    integrity = predictions['integrity']
    st.markdown(f"""
    <div class="prediction-box">
        <h4>🔧 Целостность автомобиля</h4>
        <h3>{integrity['label']}</h3>
        <div class="confidence-bar">
            <div class="confidence-fill" style="width: {integrity['confidence']*100}%">
                {integrity['confidence']:.1%}
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Overall assessment
    overall_condition = "Хорошее" if (cleanliness['label'] == "Чистый" and integrity['label'] == "Целый") else "Требует внимания"
    condition_color = "#28a745" if overall_condition == "Хорошее" else "#dc3545"
    
    st.markdown(f"""
    <div style="text-align: center; margin-top: 30px; padding: 20px; background-color: {condition_color}; color: white; border-radius: 10px;">
        <h2>🚗 Общая оценка состояния: {overall_condition}</h2>
    </div>
    """, unsafe_allow_html=True)

def batch_processing_interface():
    """Handle batch processing interface"""
    st.markdown("""
    <div style="text-align: center; margin-bottom: 30px;">
        <p style="font-size: 1.2rem; color: #666;">
            Загрузите несколько изображений или ZIP-архив для массового анализа
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Processing mode selection
    mode = st.selectbox(
        "Выберите способ загрузки",
        ["Несколько файлов", "ZIP-архив"],
        help="Выберите как вы хотите загрузить изображения для обработки"
    )
    
    if mode == "Несколько файлов":
        uploaded_files = st.file_uploader(
            "Выберите изображения автомобилей",
            type=['png', 'jpg', 'jpeg'],
            accept_multiple_files=True,
            help="Поддерживаемые форматы: PNG, JPG, JPEG. Можно выбрать несколько файлов"
        )
        
        if uploaded_files and len(uploaded_files) > 0:
            st.info(f"📋 Загружено {len(uploaded_files)} изображений")
            
            if st.button("🚀 Начать массовый анализ"):
                process_uploaded_files(uploaded_files)
    
    else:  # ZIP archive
        uploaded_zip = st.file_uploader(
            "Выберите ZIP-архив с изображениями",
            type=['zip'],
            help="Загрузите ZIP-файл, содержащий изображения автомобилей"
        )
        
        if uploaded_zip is not None:
            st.info(f"📦 Загружен архив: {uploaded_zip.name}")
            
            if st.button("🚀 Начать анализ архива"):
                process_zip_file(uploaded_zip)

def process_uploaded_files(uploaded_files):
    """Process multiple uploaded files"""
    try:
        # Initialize batch processor
        processor = BatchProcessor()
        
        # Create temporary files for processing
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            image_paths = []
            
            # Save uploaded files to temporary directory
            for uploaded_file in uploaded_files:
                file_path = temp_path / uploaded_file.name
                with open(file_path, 'wb') as f:
                    f.write(uploaded_file.getbuffer())
                image_paths.append(file_path)
            
            # Process batch using BatchProcessor for consistency
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            # Process using batch processor for unified handling
            results = processor.process_image_batch(image_paths)
            
            # Update progress for UI
            for i in range(len(results)):
                progress_bar.progress((i + 1) / len(results))
                status_text.text(f"Обработано {i + 1} из {len(results)} изображений")
            
            # Convert BatchProcessor results to display format
            display_results = []
            for result in results:
                if result['status'] == 'success' and 'predictions' in result:
                    display_results.append({
                        'filename': result['image_name'],
                        'predictions': result['predictions'],
                        'status': 'success'
                    })
                else:
                    display_results.append({
                        'filename': result['image_name'], 
                        'error': result.get('error', 'Unknown error'),
                        'status': 'error'
                    })
            
            # Display results
            display_batch_results(display_results)
            
    except Exception as e:
        st.error(f"❌ Ошибка при обработке файлов: {e}")

def process_zip_file(uploaded_zip):
    """Process ZIP file containing images"""
    try:
        # Create batch processor
        processor = BatchProcessor()
        
        # Create temporary files
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            
            # Extract ZIP file
            zip_path = temp_path / uploaded_zip.name
            with open(zip_path, 'wb') as f:
                f.write(uploaded_zip.getbuffer())
            
            # Process using batch processor
            with st.spinner("📦 Извлечение и обработка архива..."):
                results = processor.process_zip_archive(zip_path)
            
            if results:
                # Convert to display format consistent with multi-file processing
                display_results = []
                for result in results:
                    if result['status'] == 'success' and 'predictions' in result:
                        display_results.append({
                            'filename': result['image_name'],
                            'predictions': result['predictions'],
                            'status': 'success'
                        })
                    else:
                        display_results.append({
                            'filename': result['image_name'],
                            'error': result.get('error', 'Unknown error'),
                            'status': 'error'
                        })
                
                display_batch_results(display_results)
            else:
                st.warning("⚠️ Не найдены изображения в архиве")
                
    except Exception as e:
        st.error(f"❌ Ошибка при обработке архива: {e}")

def display_batch_results(results):
    """Display batch processing results"""
    if not results:
        return
    
    # Summary statistics
    successful = len([r for r in results if r['status'] == 'success'])
    failed = len([r for r in results if r['status'] == 'error'])
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("📊 Всего обработано", len(results))
    
    with col2:
        st.metric("✅ Успешно", successful)
    
    with col3:
        st.metric("❌ Ошибок", failed)
    
    # Detailed results
    st.markdown("### 📋 Подробные результаты")
    
    # Create results dataframe for display
    display_data = []
    for result in results:
        if result['status'] == 'success' and result['predictions']:
            pred = result['predictions']
            display_data.append({
                'Файл': result['filename'],
                'Статус': '✅ Успех',
                'Чистота': pred['cleanliness']['label'],
                'Уверенность (чистота)': f"{pred['cleanliness']['confidence']:.1%}",
                'Целостность': pred['integrity']['label'],
                'Уверенность (целостность)': f"{pred['integrity']['confidence']:.1%}",
                'Общая оценка': 'Хорошее' if (pred['cleanliness']['label'] == 'Чистый' and pred['integrity']['label'] == 'Целый') else 'Требует внимания'
            })
        else:
            display_data.append({
                'Файл': result['filename'],
                'Статус': f"❌ Ошибка: {result.get('error', 'Неизвестная ошибка')}",
                'Чистота': '-',
                'Уверенность (чистота)': '-',
                'Целостность': '-', 
                'Уверенность (целостность)': '-',
                'Общая оценка': '-'
            })
    
    # Display table
    df = pd.DataFrame(display_data)
    st.dataframe(df, use_container_width=True)
    
    # Export options
    if successful > 0:
        st.markdown("### 📤 Экспорт результатов")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("📄 Скачать CSV"):
                csv = df.to_csv(index=False, encoding='utf-8')
                st.download_button(
                    label="💾 Загрузить CSV файл",
                    data=csv,
                    file_name=f"car_analysis_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv"
                )
        
        with col2:
            if st.button("📊 Скачать JSON"):
                import json
                json_data = json.dumps(results, ensure_ascii=False, indent=2, default=str)
                st.download_button(
                    label="💾 Загрузить JSON файл", 
                    data=json_data,
                    file_name=f"car_analysis_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json"
                )

def single_image_processing():
    """Handle single image processing interface"""
    st.markdown("""
    <div style="text-align: center; margin-bottom: 30px;">
        <p style="font-size: 1.2rem; color: #666;">
            Загрузите фотографию автомобиля для анализа его состояния
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Load model
    with st.spinner('Загрузка модели...'):
        model, model_loaded = get_model()
    
    if not model_loaded:
        st.error("❌ Модель не загружена. Убедитесь, что файл model.pth существует или запустите обучение.")
        st.info("💡 Запустите `python train.py` для обучения модели")
        return
    
    st.success("✅ Модель успешно загружена!")
    
    # File uploader
    uploaded_file = st.file_uploader(
        "Выберите изображение автомобиля",
        type=['png', 'jpg', 'jpeg'],
        help="Поддерживаемые форматы: PNG, JPG, JPEG"
    )
    
    if uploaded_file is not None:
        # Display the uploaded image
        col1, col2, col3 = st.columns([1, 2, 1])
        
        with col2:
            image = Image.open(uploaded_file)
            st.image(image, caption="Загруженное изображение", use_column_width=True)
        
        # Make prediction
        with st.spinner('Анализ изображения...'):
            try:
                predictions = predict_image(model, image)
                display_prediction_results(predictions)
                
            except Exception as e:
                st.error(f"Ошибка при анализе изображения: {str(e)}")
                st.info("Попробуйте загрузить другое изображение")
    
    else:
        # Show example instructions
        st.markdown("""
        ### 📝 Инструкция по использованию:
        
        1. **Загрузите фото** автомобиля через кнопку выше
        2. **Подождите** завершения анализа  
        3. **Получите результат** оценки состояния:
           - 🧽 **Чистота**: чистый или грязный
           - 🔧 **Целостность**: целый или битый
        
        ### 💡 Советы для лучших результатов:
        - Используйте четкие фотографии
        - Автомобиль должен быть хорошо виден
        - Избегайте слишком темных или засвеченных снимков
        """)
        
        # Model info
        with st.expander("ℹ️ Информация о модели"):
            st.markdown("""
            **Архитектура**: ResNet18 с transfer learning  
            **Тип задачи**: Multi-label классификация  
            **Метрики**: BCEWithLogitsLoss, Accuracy, F1-Score  
            **Разработано для**: inDrive Hackathon  
            
            Модель обучена определять два независимых признака автомобиля:
            - Чистота (чистый/грязный) 
            - Целостность (целый/битый)
            """)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; margin-top: 50px;">
        <p>Разработано для <strong>inDrive Hackathon</strong> 🚀</p>
        <p>Powered by PyTorch & Streamlit</p>
    </div>
    """, unsafe_allow_html=True)

def main():
    # Header
    st.markdown('<h1 class="main-header">🚖 inDrive Car Condition Classifier</h1>', unsafe_allow_html=True)
    
    # Create tabs for different modes
    tab1, tab2 = st.tabs(["🖼️ Одно изображение", "📋 Массовая обработка"])
    
    with tab1:
        single_image_processing()
    
    with tab2:
        batch_processing_interface()

if __name__ == "__main__":
    main()
