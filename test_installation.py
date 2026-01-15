"""
Installation Verification Script
Tests that all dependencies are installed correctly
"""

import sys

def test_imports():
    """Test if all required packages can be imported"""
    print("Testing package imports...")
    print("-" * 60)
    
    packages = [
        ('pandas', 'Data manipulation'),
        ('numpy', 'Numerical computing'),
        ('sklearn', 'Machine learning'),
        ('matplotlib', 'Plotting'),
        ('seaborn', 'Statistical visualization'),
        ('nltk', 'Natural language processing'),
        ('wordcloud', 'Word cloud generation'),
        ('joblib', 'Model serialization'),
    ]
    
    failed = []
    
    for package, description in packages:
        try:
            __import__(package)
            print(f"✓ {package:<20} - {description}")
        except ImportError as e:
            print(f"✗ {package:<20} - FAILED: {e}")
            failed.append(package)
    
    # Test TensorFlow separately (it's optional for logistic regression)
    print("\nOptional packages (for neural networks):")
    print("-" * 60)
    try:
        import tensorflow as tf
        print(f"✓ tensorflow        - Version {tf.__version__}")
        print(f"✓ keras             - Deep learning")
    except ImportError:
        print(f"⚠ tensorflow        - Not installed (optional)")
        print(f"  Note: TensorFlow is only needed for LSTM/CNN models")
    
    return failed

def test_data_files():
    """Check if data files exist"""
    print("\n\nChecking data files...")
    print("-" * 60)
    
    from pathlib import Path
    
    data_dir = Path('data')
    required_files = [
        'train.csv',
        'test.csv',
        'test_labels.csv',
        'sample_submission.csv'
    ]
    
    missing = []
    
    for filename in required_files:
        filepath = data_dir / filename
        if filepath.exists():
            size = filepath.stat().st_size / (1024 * 1024)  # Convert to MB
            print(f"✓ {filename:<25} - {size:.1f} MB")
        else:
            print(f"✗ {filename:<25} - NOT FOUND")
            missing.append(filename)
    
    return missing

def test_directories():
    """Check if required directories exist"""
    print("\n\nChecking directories...")
    print("-" * 60)
    
    from pathlib import Path
    
    directories = ['data', 'src', 'models', 'notebooks']
    
    for dirname in directories:
        dirpath = Path(dirname)
        if dirpath.exists():
            print(f"✓ {dirname}/")
        else:
            print(f"✗ {dirname}/ - NOT FOUND")
            dirpath.mkdir(exist_ok=True)
            print(f"  Created directory: {dirname}/")

def test_nltk_data():
    """Check NLTK data"""
    print("\n\nChecking NLTK data...")
    print("-" * 60)
    
    import nltk
    
    required_data = [
        ('tokenizers/punkt', 'punkt'),
        ('corpora/stopwords', 'stopwords')
    ]
    
    missing = []
    
    for path, name in required_data:
        try:
            nltk.data.find(path)
            print(f"✓ {name:<20} - Available")
        except LookupError:
            print(f"✗ {name:<20} - NOT FOUND")
            missing.append(name)
    
    if missing:
        print(f"\nTo download missing NLTK data, run:")
        for name in missing:
            print(f"  python -c \"import nltk; nltk.download('{name}')\"")
    
    return missing

def run_quick_test():
    """Run a quick functionality test"""
    print("\n\nRunning quick functionality test...")
    print("-" * 60)
    
    try:
        from src.data_preprocessing import ToxicCommentPreprocessor
        
        preprocessor = ToxicCommentPreprocessor()
        
        # Test text cleaning
        test_text = "This is a TEST!!! http://example.com @user #hashtag"
        cleaned = preprocessor.clean_text(test_text)
        
        print("✓ Text preprocessing works")
        print(f"  Original: {test_text}")
        print(f"  Cleaned:  {cleaned}")
        
        return True
    except Exception as e:
        print(f"✗ Test failed: {e}")
        return False

def main():
    """Main test function"""
    print("\n")
    print("="*60)
    print("INSTALLATION VERIFICATION TEST".center(60))
    print("="*60)
    print()
    
    # Test imports
    failed_imports = test_imports()
    
    # Test directories
    test_directories()
    
    # Test data files
    missing_files = test_data_files()
    
    # Test NLTK data
    missing_nltk = test_nltk_data()
    
    # Run functionality test
    test_passed = run_quick_test()
    
    # Summary
    print("\n\n")
    print("="*60)
    print("SUMMARY".center(60))
    print("="*60)
    
    all_good = True
    
    if failed_imports:
        print(f"\n❌ Missing packages: {', '.join(failed_imports)}")
        print("   Run: pip install -r requirements.txt")
        all_good = False
    else:
        print("\n✅ All required packages installed")
    
    if missing_files:
        print(f"\n❌ Missing data files: {', '.join(missing_files)}")
        print("   Please ensure Kaggle dataset is in the data/ directory")
        all_good = False
    else:
        print("✅ All data files present")
    
    if missing_nltk:
        print(f"\n⚠️  Missing NLTK data: {', '.join(missing_nltk)}")
        print("   Run the commands shown above to download")
        all_good = False
    else:
        print("✅ NLTK data ready")
    
    if test_passed:
        print("✅ Functionality test passed")
    else:
        print("❌ Functionality test failed")
        all_good = False
    
    print("\n" + "="*60)
    
    if all_good:
        print("\n🎉 All tests passed! You're ready to go!")
        print("\nNext steps:")
        print("  1. Check QUICKSTART.md for usage examples")
        print("  2. Run: python demo.py")
        print("  3. Or start with: jupyter notebook notebooks/exploratory_analysis.ipynb")
    else:
        print("\n⚠️  Some issues detected. Please resolve them before proceeding.")
        print("\nFor help:")
        print("  1. Check README.md for detailed setup instructions")
        print("  2. Verify all requirements are installed")
        print("  3. Ensure data files are in the correct location")
    
    print("\n")

if __name__ == "__main__":
    main()
