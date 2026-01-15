"""
Demo Script for Social Media Trust & Safety Content Moderation
Shows example usage of the toxicity detection system
"""

from src.inference import ToxicityDetector
import warnings
warnings.filterwarnings('ignore')

def print_header(text):
    """Print formatted header"""
    print("\n" + "="*80)
    print(text.center(80))
    print("="*80 + "\n")

def demo_single_predictions():
    """Demo single text predictions"""
    print_header("DEMO: Single Text Predictions")
    
    # Initialize detector
    print("Initializing toxicity detector...")
    detector = ToxicityDetector(model_type='logistic', model_prefix='logistic_classifier')
    
    # Test cases
    test_cases = [
        {
            'text': "This is a great article! Thanks for sharing.",
            'description': "Clean, positive comment"
        },
        {
            'text': "I completely disagree with your point, but I respect your opinion.",
            'description': "Respectful disagreement"
        },
        {
            'text': "You're an idiot and your ideas are stupid!",
            'description': "Insulting comment"
        },
        {
            'text': "I will find you and hurt you!",
            'description': "Threatening content"
        },
        {
            'text': "This is absolutely disgusting and obscene garbage.",
            'description': "Obscene language"
        }
    ]
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n{'─'*80}")
        print(f"Test Case {i}: {test_case['description']}")
        print(f"{'─'*80}")
        print(f"Text: \"{test_case['text']}\"")
        print()
        
        result = detector.predict_single(test_case['text'], verbose=False)
        
        # Display results
        if result['is_toxic']:
            print("🚨 TOXIC CONTENT DETECTED")
            print(f"   Toxicity Score: {result['max_toxicity_score']:.4f}")
        else:
            print("✅ CLEAN CONTENT")
            print(f"   Toxicity Score: {result['max_toxicity_score']:.4f}")
        
        # Show detected categories
        detected_labels = [label for label, data in result['labels'].items() if data['detected']]
        if detected_labels:
            print(f"   Detected Categories: {', '.join(detected_labels)}")
        
        print()

def demo_batch_analysis():
    """Demo batch processing"""
    print_header("DEMO: Batch Analysis")
    
    detector = ToxicityDetector(model_type='logistic', model_prefix='logistic_classifier')
    
    comments = [
        "Great post, very informative!",
        "This is terrible content",
        "I hate everything about this",
        "Nice work, keep it up!",
        "You should be ashamed of yourself",
        "Interesting perspective, thanks for sharing",
        "What a stupid waste of time",
        "I appreciate your effort on this",
    ]
    
    print(f"Analyzing {len(comments)} comments...\n")
    results_df = detector.predict_batch(comments, threshold=0.5)
    
    # Summary statistics
    toxic_count = results_df['is_toxic'].sum()
    print(f"\n📊 Results Summary:")
    print(f"   Total comments: {len(comments)}")
    print(f"   Toxic: {toxic_count} ({toxic_count/len(comments)*100:.1f}%)")
    print(f"   Clean: {len(comments)-toxic_count} ({(len(comments)-toxic_count)/len(comments)*100:.1f}%)")
    
    # Show detailed results
    print(f"\n📋 Detailed Results:")
    print("-"*80)
    for idx, row in results_df.iterrows():
        status = "🚨 TOXIC" if row['is_toxic'] else "✅ CLEAN"
        print(f"{status} | Score: {row['max_toxicity_score']:.3f} | {row['text'][:60]}...")
    print("-"*80)

def demo_detailed_analysis():
    """Demo detailed content analysis"""
    print_header("DEMO: Detailed Content Analysis")
    
    detector = ToxicityDetector(model_type='logistic', model_prefix='logistic_classifier')
    
    # Complex comment with multiple toxic aspects
    complex_comment = """
    You people are absolutely disgusting! I can't believe you would say such stupid 
    things. This is a complete waste of time and you should all be ashamed. What 
    a bunch of idiots!
    """
    
    print("Analyzing complex comment with multiple toxic elements...\n")
    detector.analyze_content(complex_comment)

def show_model_info():
    """Show information about available models"""
    print_header("Available Models")
    
    print("This system supports multiple model types:\n")
    
    models = [
        {
            'name': 'Logistic Regression',
            'type': 'logistic',
            'speed': '⚡⚡⚡ Very Fast',
            'accuracy': '★★★☆☆ Good',
            'description': 'Best for real-time production use with good performance'
        },
        {
            'name': 'LSTM Neural Network',
            'type': 'lstm',
            'speed': '⚡⚡☆ Medium',
            'accuracy': '★★★★☆ Better',
            'description': 'Balanced approach with improved accuracy'
        },
        {
            'name': 'CNN-LSTM Hybrid',
            'type': 'cnn_lstm',
            'speed': '⚡☆☆ Slower',
            'accuracy': '★★★★★ Best',
            'description': 'Maximum accuracy for critical applications'
        }
    ]
    
    for model in models:
        print(f"📦 {model['name']} ({model['type']})")
        print(f"   Speed: {model['speed']}")
        print(f"   Accuracy: {model['accuracy']}")
        print(f"   {model['description']}")
        print()

def main():
    """Main demo function"""
    print("\n")
    print("╔" + "═"*78 + "╗")
    print("║" + "SOCIAL MEDIA TRUST & SAFETY - CONTENT MODERATION SYSTEM".center(78) + "║")
    print("║" + "Automated Toxic Content Detection Demo".center(78) + "║")
    print("╚" + "═"*78 + "╝")
    
    try:
        # Show model information
        show_model_info()
        
        input("Press Enter to start Demo 1: Single Predictions...")
        demo_single_predictions()
        
        input("\nPress Enter to start Demo 2: Batch Analysis...")
        demo_batch_analysis()
        
        input("\nPress Enter to start Demo 3: Detailed Analysis...")
        demo_detailed_analysis()
        
        print_header("Demo Complete!")
        print("✅ All demos completed successfully!")
        print("\nTo use the system:")
        print("  • Train a model: python src/model_training.py --model logistic")
        print("  • Test text: python src/inference.py --text 'Your text here'")
        print("  • Interactive mode: python src/inference.py --interactive")
        print("  • Check QUICKSTART.md for more examples")
        
    except FileNotFoundError:
        print("\n❌ Error: Model not found!")
        print("\nPlease train a model first:")
        print("  python src/model_training.py --model logistic --sample 50000")
        print("\nOr check QUICKSTART.md for detailed instructions.")
    
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\nPlease ensure:")
        print("  1. All dependencies are installed: pip install -r requirements.txt")
        print("  2. You have trained a model first")
        print("  3. Data files are in the data/ directory")

if __name__ == "__main__":
    main()
