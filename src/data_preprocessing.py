"""
Data Preprocessing Module for Toxic Comment Classification
Handles data loading, cleaning, and exploratory analysis
"""

import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Text cleaning libraries
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
    
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')


class ToxicCommentPreprocessor:
    """Preprocessor for toxic comment data"""
    
    def __init__(self, data_dir='data'):
        self.data_dir = Path(data_dir)
        self.label_columns = ['toxic', 'severe_toxic', 'obscene', 'threat', 'insult', 'identity_hate']
        self.train_df = None
        self.test_df = None
        
    def load_data(self, sample_size=None):
        """Load training and test data"""
        print("Loading data...")
        
        # Load train data
        train_path = self.data_dir / 'train.csv'
        if sample_size:
            self.train_df = pd.read_csv(train_path, nrows=sample_size)
        else:
            self.train_df = pd.read_csv(train_path)
        
        # Load test data
        test_path = self.data_dir / 'test.csv'
        if sample_size:
            self.test_df = pd.read_csv(test_path, nrows=sample_size)
        else:
            self.test_df = pd.read_csv(test_path)
        
        print(f"Training data shape: {self.train_df.shape}")
        print(f"Test data shape: {self.test_df.shape}")
        
        return self.train_df, self.test_df
    
    def explore_data(self):
        """Perform exploratory data analysis"""
        if self.train_df is None:
            print("Please load data first using load_data()")
            return
        
        print("\n" + "="*60)
        print("EXPLORATORY DATA ANALYSIS")
        print("="*60)
        
        # Basic info
        print("\nDataset Info:")
        print(f"Total comments: {len(self.train_df)}")
        print(f"Features: {self.train_df.columns.tolist()}")
        
        # Check for missing values
        print("\nMissing values:")
        print(self.train_df.isnull().sum())
        
        # Label distribution
        print("\nLabel Distribution:")
        print("-" * 40)
        for col in self.label_columns:
            count = self.train_df[col].sum()
            percentage = (count / len(self.train_df)) * 100
            print(f"{col:20s}: {count:6d} ({percentage:5.2f}%)")
        
        # Multiple labels analysis
        self.train_df['total_labels'] = self.train_df[self.label_columns].sum(axis=1)
        clean_comments = (self.train_df['total_labels'] == 0).sum()
        toxic_comments = len(self.train_df) - clean_comments
        
        print("\n" + "-" * 40)
        print(f"Clean comments: {clean_comments} ({(clean_comments/len(self.train_df))*100:.2f}%)")
        print(f"Toxic comments: {toxic_comments} ({(toxic_comments/len(self.train_df))*100:.2f}%)")
        
        # Comment length statistics
        self.train_df['comment_length'] = self.train_df['comment_text'].str.len()
        self.train_df['word_count'] = self.train_df['comment_text'].str.split().str.len()
        
        print("\nComment Statistics:")
        print("-" * 40)
        print(f"Average length: {self.train_df['comment_length'].mean():.2f} characters")
        print(f"Average word count: {self.train_df['word_count'].mean():.2f} words")
        print(f"Max length: {self.train_df['comment_length'].max()} characters")
        print(f"Min length: {self.train_df['comment_length'].min()} characters")
        
        # Sample comments
        print("\n" + "="*60)
        print("SAMPLE COMMENTS")
        print("="*60)
        
        print("\nClean Comment Example:")
        clean_sample = self.train_df[self.train_df['total_labels'] == 0].iloc[0]
        print(f"Text: {clean_sample['comment_text'][:200]}...")
        
        print("\nToxic Comment Example:")
        toxic_sample = self.train_df[self.train_df['toxic'] == 1].iloc[0]
        print(f"Text: {toxic_sample['comment_text'][:200]}...")
        print(f"Labels: {toxic_sample[self.label_columns].to_dict()}")
        
        return self.train_df
    
    def visualize_distribution(self, save_path='models/data_distribution.png'):
        """Create visualizations of label distribution"""
        if self.train_df is None:
            print("Please load data first using load_data()")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Label distribution
        ax1 = axes[0, 0]
        label_counts = self.train_df[self.label_columns].sum().sort_values(ascending=False)
        label_counts.plot(kind='bar', ax=ax1, color='coral')
        ax1.set_title('Distribution of Toxic Labels', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Label Type')
        ax1.set_ylabel('Count')
        ax1.tick_params(axis='x', rotation=45)
        
        # Clean vs Toxic
        ax2 = axes[0, 1]
        toxic_status = ['Clean', 'Toxic']
        toxic_counts = [
            (self.train_df['total_labels'] == 0).sum(),
            (self.train_df['total_labels'] > 0).sum()
        ]
        ax2.pie(toxic_counts, labels=toxic_status, autopct='%1.1f%%', startangle=90,
                colors=['lightgreen', 'lightcoral'])
        ax2.set_title('Clean vs Toxic Comments', fontsize=14, fontweight='bold')
        
        # Comment length distribution
        ax3 = axes[1, 0]
        self.train_df['comment_length'].hist(bins=50, ax=ax3, color='skyblue', edgecolor='black')
        ax3.set_title('Comment Length Distribution', fontsize=14, fontweight='bold')
        ax3.set_xlabel('Character Count')
        ax3.set_ylabel('Frequency')
        ax3.set_xlim(0, 1000)
        
        # Multiple labels
        ax4 = axes[1, 1]
        multi_label_counts = self.train_df['total_labels'].value_counts().sort_index()
        multi_label_counts.plot(kind='bar', ax=ax4, color='mediumpurple')
        ax4.set_title('Number of Labels per Comment', fontsize=14, fontweight='bold')
        ax4.set_xlabel('Number of Labels')
        ax4.set_ylabel('Count')
        ax4.tick_params(axis='x', rotation=0)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\nVisualization saved to: {save_path}")
        plt.show()
    
    @staticmethod
    def clean_text(text):
        """Clean and preprocess text"""
        if pd.isna(text):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove user mentions
        text = re.sub(r'\@\w+', '', text)
        
        # Remove special characters and digits
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def preprocess_texts(self, df, text_column='comment_text', clean=True):
        """Preprocess all texts in dataframe"""
        print("Preprocessing texts...")
        
        if clean:
            df['cleaned_text'] = df[text_column].apply(self.clean_text)
            return df['cleaned_text']
        
        return df[text_column]
    
    def get_train_test_split(self, test_size=0.2, random_state=42):
        """Split data into train and validation sets"""
        from sklearn.model_selection import train_test_split
        
        if self.train_df is None:
            print("Please load data first using load_data()")
            return None
        
        X = self.train_df['comment_text']
        y = self.train_df[self.label_columns]
        
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        print(f"\nTrain set: {len(X_train)} samples")
        print(f"Validation set: {len(X_val)} samples")
        
        return X_train, X_val, y_train, y_val


def main():
    """Main function for data preprocessing"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Preprocess toxic comment data')
    parser.add_argument('--explore', action='store_true', help='Perform exploratory analysis')
    parser.add_argument('--visualize', action='store_true', help='Create visualizations')
    parser.add_argument('--sample', type=int, default=None, help='Sample size for quick testing')
    
    args = parser.parse_args()
    
    # Initialize preprocessor
    preprocessor = ToxicCommentPreprocessor(data_dir='data')
    
    # Load data
    preprocessor.load_data(sample_size=args.sample)
    
    if args.explore:
        preprocessor.explore_data()
    
    if args.visualize:
        preprocessor.visualize_distribution()
    
    if not args.explore and not args.visualize:
        print("\nUse --explore to see data analysis or --visualize to create plots")
        print("Example: python src/data_preprocessing.py --explore --visualize")


if __name__ == "__main__":
    main()
