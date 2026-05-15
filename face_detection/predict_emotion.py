import cv2
from deepface import DeepFace

def detect_face_emotion(frame):
    """
    Detects faces in the frame and predicts the emotion using DeepFace.
    Returns the annotated frame and the detected emotion.
    """
    try:
        # DeepFace.analyze returns a list of dictionaries if multiple faces, or one dict
        # enforce_detection=False so it doesn't crash if no face is found
        results = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)
        
        # DeepFace can return a list if multiple faces are found
        if isinstance(results, list):
            result = results[0]
        else:
            result = results
            
        # Get dominant emotion
        dominant_emotion = result['dominant_emotion']
        
        # Get bounding box
        region = result.get('region', {})
        x, y, w, h = region.get('x', 0), region.get('y', 0), region.get('w', 0), region.get('h', 0)
        
        # Draw rectangle and label
        if w > 0 and h > 0:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, dominant_emotion.upper(), (x, y - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                        
        return frame, dominant_emotion
        
    except Exception as e:
        # In case of error (e.g. no face detected and enforce_detection=True)
        return frame, "Neutral"

if __name__ == "__main__":
    # Test script for local OpenCV window
    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        annotated_frame, emotion = detect_face_emotion(frame)
        cv2.imshow('Face Emotion Detection', annotated_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()
