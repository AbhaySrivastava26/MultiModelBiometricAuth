"""
Training Script for Multimodal Biometric Recognition
"""

import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os
import json

# ============================================
# CONFIGURATION
# ============================================
FEATURES_DIR = "extracted_features"
MODELS_DIR = "trained_models"
os.makedirs(MODELS_DIR, exist_ok=True)

# ============================================
# Load Features
# ============================================
def load_features():
    """Load extracted features from disk"""
    print("📥 Loading features...")
    
    features = np.load(f'{FEATURES_DIR}/features.npy')
    labels = np.load(f'{FEATURES_DIR}/labels.npy')
    
    with open(f'{FEATURES_DIR}/metadata.json', 'r') as f:
        metadata = json.load(f)
    
    print(f"✅ Loaded {len(labels)} samples")
    print(f"📊 Feature dimensions: {features.shape[1]}")
    print(f"👥 Unique users: {len(np.unique(labels))}")
    
    return features, labels, metadata

# ============================================
# Split Data
# ============================================
def split_data(features, labels, test_size=0.2):
    """Split data into training and testing sets"""
    print(f"\n✂️ Splitting data (train: {int((1-test_size)*100)}%, test: {int(test_size*100)}%)...")
    
    X_train, X_test, y_train, y_test = train_test_split(
        features, labels,
        test_size=test_size,
        random_state=42,
       
    )
    
    print(f"📚 Training samples: {len(X_train)}")
    print(f"🧪 Testing samples: {len(X_test)}")
    
    return X_train, X_test, y_train, y_test

# ============================================
# Train Multiple Models
# ============================================
def train_models(X_train, y_train):
    """Train multiple classifiers and return them"""
    print("\n🤖 Training models...")
    
    models = {}
    
    # 1. Support Vector Machine (Best for biometrics)
    print("   Training SVM...")
    svm = SVC(kernel='rbf', C=10, gamma='scale', probability=True, random_state=42)
    svm.fit(X_train, y_train)
    models['SVM'] = svm
    print("   ✅ SVM trained")
    
    # 2. Random Forest
    print("   Training Random Forest...")
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    models['RandomForest'] = rf
    print("   ✅ Random Forest trained")
    
    # 3. K-Nearest Neighbors
    print("   Training KNN...")
    knn = KNeighborsClassifier(n_neighbors=5, n_jobs=-1)
    knn.fit(X_train, y_train)
    models['KNN'] = knn
    print("   ✅ KNN trained")
    
    return models

# ============================================
# Evaluate Models
# ============================================
def evaluate_models(models, X_test, y_test):
    """Evaluate all trained models"""
    print("\n📊 Evaluating models...\n")
    
    results = {}
    
    for name, model in models.items():
        print(f"{'='*60}")
        print(f"Model: {name}")
        print(f"{'='*60}")
        
        # Predictions
        y_pred = model.predict(X_test)
        
        # Accuracy
        accuracy = accuracy_score(y_test, y_pred)
        print(f"\n🎯 Accuracy: {accuracy * 100:.2f}%")
        
        # Classification report
        print("\n📋 Classification Report:")
        print(classification_report(y_test, y_pred, zero_division=0))
        
        results[name] = {
            'accuracy': accuracy,
            'predictions': y_pred
        }
        
        print()
    
    return results

# ============================================
# Plot Confusion Matrix
# ============================================
def plot_confusion_matrix(y_test, y_pred, model_name):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True)
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(f'{MODELS_DIR}/{model_name}_confusion_matrix.png')
    print(f"   💾 Saved confusion matrix: {model_name}_confusion_matrix.png")
    plt.close()

# ============================================
# Plot Accuracy Comparison
# ============================================
def plot_accuracy_comparison(results):
    """Plot accuracy comparison of all models"""
    model_names = list(results.keys())
    accuracies = [results[name]['accuracy'] * 100 for name in model_names]
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(model_names, accuracies, color=['#3498db', '#2ecc71', '#e74c3c'])
    plt.ylabel('Accuracy (%)')
    plt.title('Model Performance Comparison')
    plt.ylim([0, 100])
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}%',
                ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig(f'{MODELS_DIR}/model_comparison.png')
    print(f"\n💾 Saved model comparison: model_comparison.png")
    plt.close()

# ============================================
# Save Best Model
# ============================================
def save_best_model(models, results):
    """Save the best performing model"""
    best_model_name = max(results, key=lambda x: results[x]['accuracy'])
    best_model = models[best_model_name]
    best_accuracy = results[best_model_name]['accuracy']
    
    print(f"\n🏆 Best Model: {best_model_name}")
    print(f"🎯 Accuracy: {best_accuracy * 100:.2f}%")
    
    # Save model
    model_path = f'{MODELS_DIR}/best_model.pkl'
    joblib.dump(best_model, model_path)
    
    # Save model info
    model_info = {
        'model_name': best_model_name,
        'accuracy': float(best_accuracy),
        'model_path': model_path
    }
    
    with open(f'{MODELS_DIR}/best_model_info.json', 'w') as f:
        json.dump(model_info, f, indent=4)
    
    print(f"💾 Saved best model: {model_path}")
    
    return best_model_name, best_model

# ============================================
# Cross Validation
# ============================================
def perform_cross_validation(model, X, y, model_name):
    """Perform k-fold cross validation"""
    print(f"\n🔄 Performing 5-fold cross-validation for {model_name}...")
    
    scores = cross_val_score(model, X, y, cv=5, scoring='accuracy', n_jobs=-1)
    
    print(f"   Cross-validation scores: {scores}")
    print(f"   Mean accuracy: {scores.mean() * 100:.2f}%")
    print(f"   Standard deviation: {scores.std() * 100:.2f}%")
    
    return scores

# ============================================
# MAIN TRAINING PIPELINE
# ============================================
def main():
    print("="*60)
    print("🚀 MULTIMODAL BIOMETRIC MODEL TRAINING")
    print("="*60)
    
    # Load features
    features, labels, metadata = load_features()
    
    # Split data
    X_train, X_test, y_train, y_test = split_data(features, labels)
    
    # Train models
    models = train_models(X_train, y_train)
    
    # Evaluate models
    results = evaluate_models(models, X_test, y_test)
    
    # Plot confusion matrices
    print("\n📊 Generating confusion matrices...")
    for name, model in models.items():
        y_pred = results[name]['predictions']
        plot_confusion_matrix(y_test, y_pred, name)
    
    # Plot accuracy comparison
    plot_accuracy_comparison(results)
    
    # Save best model
    best_name, best_model = save_best_model(models, results)
    
    # Cross validation on best model
    perform_cross_validation(best_model, features, labels, best_name)
    
    print("\n" + "="*60)
    print("🎉 TRAINING COMPLETE!")
    print("="*60)
    print(f"\n📁 All outputs saved in '{MODELS_DIR}/' folder")
    print(f"💡 Next step: Run 'test_recognition.py' to test the model!")

if __name__ == "__main__":
    main()