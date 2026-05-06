# SMS Spam Classification Project

## Description
This project implements a machine learning model to classify SMS messages as spam or ham (normal messages). It uses TF-IDF for feature extraction and a Multinomial Naive Bayes classifier.

---

## Features
- Classifies SMS messages as Spam or Ham
- Uses TF-IDF for text feature extraction
- Multinomial Naive Bayes model
- Displays accuracy and classification report
- Shows confidence score for predictions
- Highlights important words for spam messages
- Supports custom user input

---

## Files Included
- spam_classifier.py – Main Python code for training and testing the model  
- spam.csv – Dataset used for training  
- spam_model.pkl – Saved trained model (optional)  
- README.md – Project documentation  

---

## Requirements
- Python 3  
- pandas  
- scikit-learn  

---

## How to Run
1. Open the project folder in VS Code or terminal  
2. Run the following command:

   python3 spam_classifier.py

3. The program will display:
   - Accuracy  
   - Classification report  
   - Confusion matrix  
   - Demo message predictions  

4. You can also enter custom messages to test the model.

---

## Example Output
Accuracy: 0.97

Message: WINNER!! You have been selected for a FREE vacation  
Prediction: Spam  
Confidence: 0.95  

Message: Hey are you coming to class today?  
Prediction: Ham  
Confidence: 0.99  

---

## How It Works
1. Messages are cleaned and converted to lowercase  
2. TF-IDF converts text into numerical features  
3. Naive Bayes learns patterns from the dataset  
4. New messages are classified based on learned patterns  

---

## Limitations
- May misclassify unclear or unusual messages  
- Depends on dataset quality  
- Does not fully understand context  

---

## Future Improvements
- Use larger datasets  
- Try more advanced models  
- Improve preprocessing  

---

## Notes
- The model achieves approximately 96–97% accuracy  
- Provides confidence scores for predictions  
- Highlights important words contributing to spam detection  