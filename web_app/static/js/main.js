// Main JavaScript for Medicine Authenticity Checker

class MedicineChecker {
    constructor() {
        this.fileInput = document.getElementById('fileInput');
        this.uploadArea = document.getElementById('uploadArea');
        this.previewContainer = document.getElementById('previewContainer');
        this.previewImage = document.getElementById('previewImage');
        this.checkButton = document.getElementById('checkButton');
        this.clearButton = document.getElementById('clearButton');
        this.loading = document.getElementById('loading');
        this.result = document.getElementById('result');
        
        this.initializeEventListeners();
    }
    
    initializeEventListeners() {
        // File input change
        this.fileInput.addEventListener('change', (e) => {
            this.handleFileSelect(e.target.files[0]);
        });
        
        // Upload area click
        this.uploadArea.addEventListener('click', () => {
            this.fileInput.click();
        });
        
        // Drag and drop events
        this.uploadArea.addEventListener('dragover', (e) => {
            e.preventDefault();
            this.uploadArea.classList.add('dragover');
        });
        
        this.uploadArea.addEventListener('dragleave', () => {
            this.uploadArea.classList.remove('dragover');
        });
        
        this.uploadArea.addEventListener('drop', (e) => {
            e.preventDefault();
            this.uploadArea.classList.remove('dragover');
            const file = e.dataTransfer.files[0];
            if (file && this.isValidImageFile(file)) {
                this.handleFileSelect(file);
            }
        });
        
        // Button clicks
        this.checkButton.addEventListener('click', () => {
            this.checkAuthenticity();
        });
        
        this.clearButton.addEventListener('click', () => {
            this.clearAll();
        });
    }
    
    isValidImageFile(file) {
        const validTypes = ['image/jpeg', 'image/jpg', 'image/png', 'image/bmp'];
        return validTypes.includes(file.type);
    }
    
    handleFileSelect(file) {
        if (!file) return;
        
        if (!this.isValidImageFile(file)) {
            this.showError('Please select a valid image file (JPEG, PNG, BMP)');
            return;
        }
        
        // Show preview
        const reader = new FileReader();
        reader.onload = (e) => {
            this.previewImage.src = e.target.result;
            this.previewContainer.style.display = 'block';
            this.checkButton.disabled = false;
            this.hideResult();
        };
        reader.readAsDataURL(file);
        
        // Store file for later use
        this.selectedFile = file;
    }
    
    async checkAuthenticity() {
        if (!this.selectedFile) {
            this.showError('Please select an image first');
            return;
        }
        
        this.showLoading();
        this.checkButton.disabled = true;
        
        try {
            const formData = new FormData();
            formData.append('file', this.selectedFile);
            
            const response = await fetch('/predict', {
                method: 'POST',
                body: formData
            });
            
            const data = await response.json();
            
            if (data.error) {
                this.showError(data.error);
            } else {
                this.showResult(data.result, data.confidence);
            }
        } catch (error) {
            this.showError('An error occurred while processing the image');
            console.error('Error:', error);
        } finally {
            this.hideLoading();
            this.checkButton.disabled = false;
        }
    }
    
    showLoading() {
        this.loading.style.display = 'block';
        this.hideResult();
    }
    
    hideLoading() {
        this.loading.style.display = 'none';
    }
    
    showResult(result, confidence) {
        this.result.className = 'result ' + result.toLowerCase();
        this.result.innerHTML = `
            <h3>Result: ${result}</h3>
            <div class="confidence">Confidence: ${confidence}%</div>
            <p>${this.getResultMessage(result, confidence)}</p>
        `;
        this.result.style.display = 'block';
    }
    
    getResultMessage(result, confidence) {
        if (result === 'Authentic') {
            if (confidence > 90) {
                return 'This medicine appears to be authentic with high confidence.';
            } else if (confidence > 70) {
                return 'This medicine likely appears to be authentic, but consider additional verification.';
            } else {
                return 'This medicine may be authentic, but the confidence is low. Please verify with additional methods.';
            }
        } else {
            if (confidence > 90) {
                return 'WARNING: This medicine appears to be counterfeit with high confidence. Do not use this medicine!';
            } else if (confidence > 70) {
                return 'WARNING: This medicine likely appears to be counterfeit. Seek professional verification immediately.';
            } else {
                return 'This medicine may be counterfeit. Please verify with additional methods before use.';
            }
        }
    }
    
    showError(message) {
        this.result.className = 'result error';
        this.result.innerHTML = `<h3>Error</h3><p>${message}</p>`;
        this.result.style.display = 'block';
    }
    
    hideResult() {
        this.result.style.display = 'none';
    }
    
    clearAll() {
        this.fileInput.value = '';
        this.selectedFile = null;
        this.previewContainer.style.display = 'none';
        this.checkButton.disabled = true;
        this.hideResult();
        this.hideLoading();
    }
}

// Initialize the application when DOM is loaded
document.addEventListener('DOMContentLoaded', () => {
    new MedicineChecker();
});