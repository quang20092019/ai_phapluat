# -*- coding: utf-8 -*-
from sentence_transformers import SentenceTransformer, InputExample, losses
from sentence_transformers.evaluation import EmbeddingSimilarityEvaluator
from torch.utils.data import DataLoader

# 1. Load model hiện tại
base_model = SentenceTransformer("BAAI/bge-m3")
print("✅ Loaded base model BAAI/bge-m3")

# 2. Chuẩn bị dữ liệu training
def create_legal_training_data():
    legal_qa_pairs = [
        ("Hôn nhân là gì?", "hôn nhân là quan hệ giữa vợ và chồng sau khi kết hôn"),
        ("Tuổi kết hôn của nam giới?", "Nam từ đủ 20 tuổi"),
        ("Tuổi kết hôn của nữ giới?", "nữ từ đủ 18 tuổi trở lên"),
        ("Điều kiện kết hôn hợp pháp?", "Tự nguyện quyết định kết hôn; Không bị mất năng lực hành vi dân sự"),
        ("Các trường hợp cấm kết hôn?", "kết hôn giả tạo, tảo hôn, cưỡng ép, đang có vợ/chồng mà kết hôn với người khác"),
        ("Ly hôn thuận tình là gì?", "vợ chồng cùng yêu cầu, tự nguyện, đã thỏa thuận chia tài sản, nuôi con"),
        ("Khi nào hôn nhân chấm dứt?", "Chấm dứt hôn nhân do ly hôn hoặc do vợ hoặc chồng chết"),
    ]
    
    examples = []
    
    for question, correct_answer in legal_qa_pairs:
        # Positive example
        examples.append(InputExample(texts=[question, correct_answer], label=1.0))
        
        # Negative examples
        for other_question, other_answer in legal_qa_pairs:
            if other_answer != correct_answer:
                examples.append(InputExample(texts=[question, other_answer], label=0.0))
                break
    
    print(f"✅ Created {len(examples)} training examples")
    return examples

# 3. Tạo evaluation data
def create_evaluator():
    """Tạo evaluator để đo performance trong quá trình training"""
    eval_examples = [
        # Test cases để đánh giá model
        InputExample(texts=["Tuổi kết hôn tối thiểu?", "Nam từ đủ 20 tuổi, nữ từ đủ 18 tuổi"], label=0.9),
        InputExample(texts=["Điều kiện ly hôn?", "vợ chồng cùng yêu cầu, tự nguyện"], label=0.8),
        InputExample(texts=["Hôn nhân đồng tính?", "Nhà nước không thừa nhận hôn nhân giữa những người cùng giới tính"], label=0.9),
        # Negative examples
        InputExample(texts=["Tuổi kết hôn?", "Hôn nhân chấm dứt khi vợ/chồng chết"], label=0.1),
        InputExample(texts=["Ly hôn?", "Nam từ đủ 20 tuổi"], label=0.1),
    ]
    
    evaluator = EmbeddingSimilarityEvaluator.from_input_examples(
        eval_examples, 
        name='legal_eval'
    )
    
    return evaluator

# 4. Fine-tune model với evaluator
def fine_tune_model():
    print("🎓 Bắt đầu fine-tune model cho domain pháp luật...")
    
    # Tạo training data
    train_examples = create_legal_training_data()
    train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=8)
    
    # Tạo evaluator
    evaluator = create_evaluator()
    
    # Định nghĩa loss function
    train_loss = losses.CosineSimilarityLoss(base_model)
    
    # Fine-tune với evaluator
    base_model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        epochs=5,
        warmup_steps=100,
        output_path='./fine_tuned_legal_bge_m3',
        save_best_model=True,
        show_progress_bar=True,
        evaluator=evaluator,           # ← THÊM evaluator
        evaluation_steps=100           # ← Giảm xuống để eval thường xuyên hơn
    )
    
    print("✅ Fine-tuning hoàn thành!")
    print("📁 Model đã được lưu tại: ./fine_tuned_legal_bge_m3")
    
    return base_model

if __name__ == "__main__":
    fine_tuned_model = fine_tune_model()