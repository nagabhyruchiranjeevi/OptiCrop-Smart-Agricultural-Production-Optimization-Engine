import unittest
import json
from app import app

class FlaskAppTestCase(unittest.TestCase):
    def setUp(self):
        # Configure the app for testing
        app.config['TESTING'] = True
        self.client = app.test_client()

    def test_home_page(self):
        """Test that the homepage load succeeds."""
        response = self.client.get('/')
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'OptiCrop', response.data)

    def test_recommend_page(self):
        """Test that the recommendation page load succeeds."""
        response = self.client.get('/recommend')
        self.assertEqual(response.status_code, 200)

    def test_api_predict_success(self):
        """Test that API prediction succeeds with valid data."""
        payload = {
            'N': 50,
            'P': 50,
            'K': 50,
            'temperature': 25.0,
            'humidity': 80.0,
            'ph': 6.5,
            'rainfall': 200.0
        }
        response = self.client.post(
            '/api/predict',
            data=json.dumps(payload),
            content_type='application/json'
        )
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data.decode('utf-8'))
        self.assertEqual(data['error'], False)
        self.assertIn('prediction', data)
        self.assertTrue(isinstance(data['prediction'], str))

    def test_api_predict_invalid_data(self):
        """Test that API prediction fails gracefully with non-numeric data."""
        payload = {
            'N': 'invalid_nitrogen_value',
            'P': 50,
            'K': 50,
            'temperature': 25.0,
            'humidity': 80.0,
            'ph': 6.5,
            'rainfall': 200.0
        }
        response = self.client.post(
            '/api/predict',
            data=json.dumps(payload),
            content_type='application/json'
        )
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data.decode('utf-8'))
        self.assertEqual(data['error'], True)
        self.assertIn('message', data)

    def test_form_predict_success(self):
        """Test that form-based prediction succeeds with valid data."""
        payload = {
            'N': '50',
            'P': '50',
            'K': '50',
            'temperature': '25.0',
            'humidity': '80.0',
            'ph': '6.5',
            'rainfall': '200.0'
        }
        response = self.client.post(
            '/predict',
            data=payload
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'Recommended', response.data)

if __name__ == '__main__':
    unittest.main()
