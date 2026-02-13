/* ============================================================
   RETAIL SHIELD AI - FRONTEND JAVASCRIPT
   ============================================================ */

// Configuration
const API_BASE_URL = 'http://localhost:8000/api';  // FastAPI backend
const IMAGE_MAX_SIZE = 10 * 1024 * 1024; // 10MB
const COLORS = {
    cash: '#00ff00',
    hand: '#ffff00',
    product: '#00ffff',
    cashier: '#ff00ff',
    customer: '#ff6b9d',
    scan: '#c44569',
    bag: '#c44569',
    payment: '#f8b400',
    kiosk: '#4caf50',
    counter: '#2196f3'
};

// State
let currentImage = null;
let detections = [];
let currentModel = 'yolov8m';

// DOM Elements
const imageInput = document.getElementById('imageInput');
const dropZone = document.getElementById('dropZone');
const canvas = document.getElementById('canvas');
const placeholder = document.getElementById('placeholder');
const loadingOverlay = document.getElementById('loadingOverlay');
const confidenceSlider = document.getElementById('confidence');
const confValue = document.getElementById('confValue');
const modelSelect = document.getElementById('modelSelect');
const analyzeBtn = document.getElementById('analyzeBtn');
const fileName = document.getElementById('fileName');
const fileNameText = document.getElementById('fileNameText');

// Event Listeners
dropZone.addEventListener('click', () => imageInput.click());
dropZone.addEventListener('dragover', handleDragOver);
dropZone.addEventListener('dragleave', handleDragLeave);
dropZone.addEventListener('drop', handleDrop);
imageInput.addEventListener('change', handleImageSelect);
confidenceSlider.addEventListener('input', updateConfidenceDisplay);
modelSelect.addEventListener('change', (e) => {
    currentModel = e.target.value;
});
analyzeBtn.addEventListener('click', analyzeImage);

// ============================================================
// IMAGE HANDLING
// ============================================================

function handleDragOver(e) {
    e.preventDefault();
    dropZone.classList.add('drag-over');
}

function handleDragLeave() {
    dropZone.classList.remove('drag-over');
}

function handleDrop(e) {
    e.preventDefault();
    dropZone.classList.remove('drag-over');
    
    const files = e.dataTransfer.files;
    if (files.length > 0) {
        loadImage(files[0]);
    }
}

function handleImageSelect(e) {
    const file = e.target.files[0];
    if (file) {
        loadImage(file);
    }
}

function loadImage(file) {
    // Validate file size
    if (file.size > IMAGE_MAX_SIZE) {
        alert('Image size exceeds 10MB limit');
        return;
    }
    
    if (!file.type.startsWith('image/')) {
        alert('Please select a valid image file');
        return;
    }
    
    const reader = new FileReader();
    reader.onload = (e) => {
        const img = new Image();
        img.onload = () => {
            currentImage = img;
            displayImage(img);
            updateFileName(file.name);
            clearResults();
        };
        img.src = e.target.result;
    };
    reader.readAsDataURL(file);
}

function displayImage(img) {
    // Set canvas size to match image
    const ctx = canvas.getContext('2d');
    canvas.width = img.width;
    canvas.height = img.height;
    ctx.drawImage(img, 0, 0);
    
    // Hide placeholder, show canvas
    placeholder.style.display = 'none';
    canvas.style.display = 'block';
}

function updateFileName(name) {
    fileNameText.textContent = name;
    fileName.style.display = 'flex';
}

function clearImage() {
    currentImage = null;
    imageInput.value = '';
    placeholder.style.display = 'flex';
    canvas.style.display = 'none';
    fileName.style.display = 'none';
    clearResults();
}

// ============================================================
// SETTINGS
// ============================================================

function updateConfidenceDisplay() {
    confValue.textContent = parseFloat(confidenceSlider.value).toFixed(2);
}

function getSettings() {
    return {
        model: modelSelect.value,
        confidence: parseFloat(confidenceSlider.value),
        preprocessing: document.getElementById('preprocessing').checked,
        nms: document.getElementById('nms').checked
    };
}

// ============================================================
// ANALYSIS & API
// ============================================================

async function analyzeImage() {
    if (!currentImage) {
        alert('Please upload an image first');
        return;
    }
    
    showLoading(true);
    
    try {
        // Convert canvas to blob
        canvas.toBlob(async (blob) => {
            const formData = new FormData();
            formData.append('image', blob);
            formData.append('settings', JSON.stringify(getSettings()));
            
            // Call backend API
            const response = await fetch(`${API_BASE_URL}/detect`, {
                method: 'POST',
                body: formData
            });
            
            if (!response.ok) {
                throw new Error(`API error: ${response.status}`);
            }
            
            const result = await response.json();
            
            // Process results
            detections = result.detections;
            displayResults(result);
            drawDetections(result.detections, result.annotated_image);
        });
    } catch (error) {
        console.error('Analysis error:', error);
        alert('Error analyzing image: ' + error.message);
    } finally {
        showLoading(false);
    }
}

// ============================================================
// RESULTS DISPLAY
// ============================================================

function displayResults(result) {
    // Update detection summary
    document.getElementById('detectionCount').textContent = result.detections.length;
    document.getElementById('processingTime').textContent = result.processing_time + 'ms';
    
    const avgConf = result.detections.length > 0
        ? (result.detections.reduce((sum, d) => sum + d.confidence, 0) / result.detections.length * 100).toFixed(1)
        : '-';
    document.getElementById('avgConfidence').textContent = avgConf + '%';
    
    // Update risk assessment
    const riskScore = calculateRiskScore(result.detections);
    updateRiskGauge(riskScore);
    generateAlerts(result.detections);
    
    // Update detections list
    displayDetectionsList(result.detections);
    
    // Update class distribution
    displayClassDistribution(result.detections);
}

function displayDetectionsList(detections) {
    const list = document.getElementById('detectionsList');
    
    if (detections.length === 0) {
        list.innerHTML = '<p class="empty-state">No detections</p>';
        return;
    }
    
    list.innerHTML = detections.map(d => `
        <div class="detection-item">
            <div>
                <span class="detection-class">${d.class_name}</span>
            </div>
            <span class="detection-confidence">${(d.confidence * 100).toFixed(1)}%</span>
        </div>
    `).join('');
}

function displayClassDistribution(detections) {
    const distribution = {};
    detections.forEach(d => {
        distribution[d.class_name] = (distribution[d.class_name] || 0) + 1;
    });
    
    const container = document.getElementById('classDistribution');
    if (Object.keys(distribution).length === 0) {
        container.innerHTML = '<p class="empty-state">No detections</p>';
        return;
    }
    
    const total = detections.length;
    const html = Object.entries(distribution)
        .sort((a, b) => b[1] - a[1])
        .map(([className, count]) => {
            const percentage = (count / total) * 100;
            return `
                <div class="distribution-bar">
                    <span class="distribution-label">${className}</span>
                    <div class="distribution-bg">
                        <div class="distribution-fill" style="width: ${percentage}%">
                            ${count}
                        </div>
                    </div>
                </div>
            `;
        }).join('');
    
    container.innerHTML = html;
}

function drawDetections(detections, annotatedImageUrl) {
    if (annotatedImageUrl) {
        const img = new Image();
        img.onload = () => {
            const ctx = canvas.getContext('2d');
            ctx.drawImage(img, 0, 0);
        };
        img.src = annotatedImageUrl;
    }
}

// ============================================================
// RISK SCORING
// ============================================================

function calculateRiskScore(detections) {
    if (detections.length === 0) {
        return { score: 0, level: 'LOW', status: 'Safe - No anomalies detected' };
    }
    
    let riskScore = 0;
    const classes = detections.map(d => d.class_name);
    const hasHigh = (name) => classes.includes(name);
    
    // Loss prevention logic
    // High-risk: Cash + Hand without payment/scan
    if (hasHigh('cash') && hasHigh('hand')) {
        if (!hasHigh('payment') && !hasHigh('scan')) {
            riskScore += 0.8;
        } else {
            riskScore += 0.3;
        }
    }
    
    // Medium-risk: Product + Bag without scan
    if (hasHigh('product') && hasHigh('bag')) {
        if (!hasHigh('scan')) {
            riskScore += 0.5;
        } else {
            riskScore += 0.1;
        }
    }
    
    // Low-risk: Normal checkout flow detected
    if (hasHigh('product') && hasHigh('scan') && hasHigh('payment')) {
        riskScore -= 0.3;
    }
    
    // Number of detections risk
    const detectionCount = detections.length;
    if (detectionCount <= 2) {
        riskScore += 0.1;
    } else if (detectionCount <= 5) {
        riskScore += 0.2;
    } else {
        riskScore += 0.3;
    }
    
    // Normalize score
    riskScore = Math.max(0, Math.min(1, riskScore));
    
    let level = 'LOW';
    let status = '✓ Safe - Low risk detected';
    
    if (riskScore < 0.33) {
        level = 'LOW';
        status = '✓ Safe - Normal checkout flow';
    } else if (riskScore < 0.66) {
        level = 'MEDIUM';
        status = '⚠ Medium Risk - Monitor account';
    } else {
        level = 'HIGH';
        status = '🚨 High Risk - Potential loss prevention issue';
    }
    
    return { score: riskScore, level, status };
}

function updateRiskGauge(risk) {
    const riskPercentage = document.getElementById('riskPercentage');
    const riskLevel = document.getElementById('riskLevel');
    const riskStatus = document.getElementById('riskStatus');
    const riskGauge = document.getElementById('riskGauge');
    
    const percentage = (risk.score * 100).toFixed(0);
    riskPercentage.textContent = percentage + '%';
    riskLevel.textContent = risk.level;
    riskStatus.innerHTML = `<p>${risk.status}</p>`;
    
    // Update risk level styling
    riskStatus.className = 'risk-status ' + risk.level.toLowerCase();
}

function generateAlerts(detections) {
    const alertsList = document.getElementById('alertsList');
    const alerts = [];
    const classes = detections.map(d => d.class_name);
    const hasClass = (name) => classes.includes(name);
    
    // Rule-based alerts
    if (hasClass('cash') && hasClass('hand') && !hasClass('payment') && !hasClass('scan')) {
        alerts.push({
            title: '🚨 Unmonitored Cash Handling',
            description: 'Cash detected near hand without scan/payment activity'
        });
    }
    
    if (hasClass('product') && hasClass('bag') && !hasClass('scan')) {
        alerts.push({
            title: '⚠️ Unscanned Product',
            description: 'Product placed in bag without scan detection'
        });
    }
    
    if (hasClass('customer') && hasClass('cashier') && detections.filter(d => d.class_name === 'customer').length > 1) {
        alerts.push({
            title: '⚠️ Multiple Customers',
            description: 'Multiple customers detected at single register'
        });
    }
    
    if (detections.length > 8) {
        alerts.push({
            title: '⚠️ High Activity',
            description: 'Unusual number of objects detected in scene'
        });
    }
    
    if (alerts.length === 0) {
        alertsList.innerHTML = '<p class="empty-state">No alerts</p>';
    } else {
        alertsList.innerHTML = alerts.map(alert => `
            <div class="alert-item">
                <div class="alert-title">${alert.title}</div>
                <div class="alert-description">${alert.description}</div>
            </div>
        `).join('');
    }
}

function clearResults() {
    detections = [];
    document.getElementById('detectionCount').textContent = '0';
    document.getElementById('processingTime').textContent = '-';
    document.getElementById('avgConfidence').textContent = '-';
    document.getElementById('detectionsList').innerHTML = '<p class="empty-state">No detections yet</p>';
    document.getElementById('classDistribution').innerHTML = '<p class="empty-state">Run detection to see distribution</p>';
    document.getElementById('alertsList').innerHTML = '<p class="empty-state">No alerts</p>';
    document.getElementById('riskPercentage').textContent = '0%';
    document.getElementById('riskLevel').textContent = '-';
    document.getElementById('riskStatus').innerHTML = '<p>Upload an image to calculate risk score</p>';
}

// ============================================================
// UI HELPERS
// ============================================================

function showLoading(show) {
    const overlay = document.getElementById('loadingOverlay');
    if (show) {
        overlay.classList.add('active');
        analyzeBtn.disabled = true;
    } else {
        overlay.classList.remove('active');
        analyzeBtn.disabled = false;
    }
}

// Initialize
document.addEventListener('DOMContentLoaded', () => {
    console.log('Retail Shield AI Frontend Loaded');
    updateConfidenceDisplay();
});
