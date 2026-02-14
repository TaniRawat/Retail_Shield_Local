/* ============================================================
   RETAIL SHIELD AI - FRONTEND JAVASCRIPT
   Real-Time Detection with Webcam/Video Support
   ============================================================ */

// Configuration
const API_BASE_URL = 'http://localhost:8000/api';
const IMAGE_MAX_SIZE = 10 * 1024 * 1024; // 10MB
const COLORS = {
    cash: '#00ff00',
    hand: '#00ffff',
    product: '#ffa500',
    cashier: '#ff00ff',
    customer: '#ff6b9d',
    scan: '#8b00ff',
    bag: '#00bfff',
    payment: '#ffd700',
    kiosk: '#228b22',
    counter: '#2196f3',
    class_10: '#ff4500'
};

// State
let currentImage = null;
let detections = [];
let currentModel = 'yolov8m';
let currentMode = 'image'; // 'image', 'webcam', 'video'

// Webcam/Video State
let webcamStream = null;
let isWebcamRunning = false;
let detectionLoop = null;
let frameCount = 0;
let lastFpsTime = Date.now();
let currentFps = 0;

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
const videoElement = document.getElementById('videoElement');
const overlayCanvas = document.getElementById('overlayCanvas');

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
        nms: document.getElementById('nms').checked,
        highAccuracy: document.getElementById('highAccuracy').checked,
        multiScale: document.getElementById('multiScale').checked,
        handDetection: document.getElementById('handDetection')?.checked ?? true,
        gestureRecognition: document.getElementById('gestureRecognition')?.checked ?? true,
        currencyDetection: document.getElementById('currencyDetection')?.checked ?? true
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
    const hasHigh = (name) => classes.some(c => c.toLowerCase().includes(name.toLowerCase()));
    
    // ============ GESTURE-BASED RISK ============
    const gestures = detections.filter(d => d.source === 'gesture' && d.gesture_info);
    for (const gesture of gestures) {
        const risk = gesture.gesture_info.risk;
        if (risk === 'high') {
            riskScore += 0.4;  // Grabbing gesture is high risk
        } else if (risk === 'medium') {
            riskScore += 0.2;  // Reaching/pointing is medium
        } else {
            riskScore += 0.05; // Low risk gestures
        }
    }
    
    // ============ LOSS PREVENTION LOGIC ============
    // High-risk: Cash + Hand without payment/scan
    if (hasHigh('cash') && hasHigh('hand')) {
        if (!hasHigh('payment') && !hasHigh('scan')) {
            riskScore += 0.6;
        } else {
            riskScore += 0.2;
        }
    }
    
    // High-risk: Grabbing gesture + Cash
    if (hasHigh('grabbing') && hasHigh('cash')) {
        riskScore += 0.5;
    }
    
    // Medium-risk: Product + Bag without scan
    if (hasHigh('product') && hasHigh('bag')) {
        if (!hasHigh('scan')) {
            riskScore += 0.4;
        } else {
            riskScore += 0.1;
        }
    }
    
    // Low-risk: Normal checkout flow detected
    if (hasHigh('product') && hasHigh('scan') && hasHigh('payment')) {
        riskScore -= 0.3;
    }
    
    // Number of detections risk (reduced weight)
    const detectionCount = detections.length;
    if (detectionCount <= 2) {
        riskScore += 0.05;
    } else if (detectionCount <= 5) {
        riskScore += 0.1;
    } else {
        riskScore += 0.15;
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
        status = '⚠ Medium Risk - Monitor activity';
    } else {
        level = 'HIGH';
        status = '🚨 High Risk - Suspicious behavior detected';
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
    console.log('Retail Shield AI Frontend Loaded - Real-Time Detection Enabled');
    updateConfidenceDisplay();
    initializeVideoDropZone();
});

// ============================================================
// INPUT MODE SWITCHING
// ============================================================

function switchInputMode(mode) {
    // Stop any running webcam/video
    if (isWebcamRunning) {
        stopWebcam();
    }
    
    currentMode = mode;
    
    // Update tabs
    document.querySelectorAll('.tab-btn').forEach(btn => btn.classList.remove('active'));
    document.getElementById('tab' + mode.charAt(0).toUpperCase() + mode.slice(1)).classList.add('active');
    
    // Show/hide input modes
    document.getElementById('imageInputMode').style.display = mode === 'image' ? 'block' : 'none';
    document.getElementById('webcamInputMode').style.display = mode === 'webcam' ? 'block' : 'none';
    document.getElementById('videoInputMode').style.display = mode === 'video' ? 'block' : 'none';
    
    // Update placeholder
    if (mode === 'webcam') {
        placeholder.querySelector('p').textContent = 'Click "Start Camera" to begin';
    } else if (mode === 'video') {
        placeholder.querySelector('p').textContent = 'Upload a video file to analyze';
    } else {
        placeholder.querySelector('p').textContent = 'Upload an image or start webcam';
    }
    
    // Reset display
    videoElement.style.display = 'none';
    overlayCanvas.style.display = 'none';
    canvas.style.display = 'none';
    placeholder.style.display = 'flex';
    
    clearResults();
}

// ============================================================
// WEBCAM FUNCTIONS
// ============================================================

async function startWebcam() {
    try {
        const constraints = {
            video: {
                width: { ideal: 1280 },
                height: { ideal: 720 },
                facingMode: 'environment' // Prefer back camera on mobile
            }
        };
        
        webcamStream = await navigator.mediaDevices.getUserMedia(constraints);
        videoElement.srcObject = webcamStream;
        
        // Wait for video to be ready
        await new Promise((resolve) => {
            videoElement.onloadedmetadata = () => {
                videoElement.play();
                resolve();
            };
        });
        
        // Setup display
        videoElement.style.display = 'block';
        overlayCanvas.style.display = 'block';
        overlayCanvas.width = videoElement.videoWidth;
        overlayCanvas.height = videoElement.videoHeight;
        placeholder.style.display = 'none';
        canvas.style.display = 'none';
        
        // Update UI
        document.getElementById('startWebcamBtn').style.display = 'none';
        document.getElementById('stopWebcamBtn').style.display = 'inline-block';
        document.getElementById('webcamStatus').textContent = '🔴 Live - Detection Running';
        document.getElementById('fpsDisplay').style.display = 'flex';
        
        isWebcamRunning = true;
        frameCount = 0;
        lastFpsTime = Date.now();
        
        // Start detection loop
        startDetectionLoop();
        
    } catch (error) {
        console.error('Webcam error:', error);
        document.getElementById('webcamStatus').textContent = '❌ Camera access denied or unavailable';
    }
}

function stopWebcam() {
    isWebcamRunning = false;
    
    if (detectionLoop) {
        cancelAnimationFrame(detectionLoop);
        detectionLoop = null;
    }
    
    if (webcamStream) {
        webcamStream.getTracks().forEach(track => track.stop());
        webcamStream = null;
    }
    
    videoElement.srcObject = null;
    videoElement.style.display = 'none';
    overlayCanvas.style.display = 'none';
    placeholder.style.display = 'flex';
    
    document.getElementById('startWebcamBtn').style.display = 'inline-block';
    document.getElementById('stopWebcamBtn').style.display = 'none';
    document.getElementById('webcamStatus').textContent = 'Click "Start Camera" to begin live detection';
    document.getElementById('fpsDisplay').style.display = 'none';
    
    clearResults();
}

function startDetectionLoop() {
    if (!isWebcamRunning) return;
    
    processWebcamFrame();
}

async function processWebcamFrame() {
    if (!isWebcamRunning) return;
    
    try {
        // Capture frame from video
        const tempCanvas = document.createElement('canvas');
        tempCanvas.width = videoElement.videoWidth;
        tempCanvas.height = videoElement.videoHeight;
        const tempCtx = tempCanvas.getContext('2d');
        tempCtx.drawImage(videoElement, 0, 0);
        
        // Convert to blob
        const blob = await new Promise(resolve => tempCanvas.toBlob(resolve, 'image/jpeg', 0.8));
        
        // Send to API
        const formData = new FormData();
        formData.append('image', blob);
        formData.append('settings', JSON.stringify({
            ...getSettings(),
            fastMode: true // Enable fast mode for webcam
        }));
        
        const response = await fetch(`${API_BASE_URL}/detect/webcam`, {
            method: 'POST',
            body: formData
        });
        
        if (response.ok) {
            const result = await response.json();
            
            // Draw detections on overlay canvas
            drawWebcamDetections(result.detections);
            
            // Update results display
            displayResults(result);
            
            // Update FPS counter
            frameCount++;
            const now = Date.now();
            if (now - lastFpsTime >= 1000) {
                currentFps = frameCount;
                frameCount = 0;
                lastFpsTime = now;
                document.getElementById('fpsValue').textContent = currentFps;
            }
            document.getElementById('liveDetectionCount').textContent = result.detections.length;
        }
    } catch (error) {
        console.error('Frame processing error:', error);
    }
    
    // Schedule next frame (throttle to ~10-15 FPS for smooth detection)
    if (isWebcamRunning) {
        setTimeout(() => requestAnimationFrame(processWebcamFrame), 66); // ~15 FPS
    }
}

function drawWebcamDetections(detections) {
    const ctx = overlayCanvas.getContext('2d');
    ctx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
    
    // Risk colors for gesture detection
    const RISK_COLORS = {
        'high': '#ff0000',    // Red
        'medium': '#ff9900',  // Orange
        'low': '#00ff00',     // Green
        'unknown': '#00ffff'  // Cyan
    };
    
    detections.forEach(det => {
        const { x1, y1, x2, y2 } = det.bbox;
        const width = x2 - x1;
        const height = y2 - y1;
        
        // Determine color based on detection type
        let color;
        let label;
        
        if (det.source === 'gesture' && det.gesture_info) {
            // Gesture detection - use risk-based color
            color = RISK_COLORS[det.gesture_info.risk] || RISK_COLORS['unknown'];
            label = `${det.gesture_info.behavior}: ${(det.confidence * 100).toFixed(0)}%`;
            
            // Draw dashed border for gestures
            ctx.setLineDash([8, 4]);
            ctx.strokeStyle = color;
            ctx.lineWidth = 3;
            ctx.strokeRect(x1, y1, width, height);
            ctx.setLineDash([]);
            
            // Draw gesture info pill
            ctx.font = 'bold 14px Arial';
            const textWidth = ctx.measureText(label).width;
            
            // Background with alpha
            ctx.fillStyle = color + 'CC';
            ctx.beginPath();
            ctx.roundRect(x1, y1 - 28, textWidth + 16, 26, 5);
            ctx.fill();
            
            // Text
            ctx.fillStyle = '#ffffff';
            ctx.fillText(label, x1 + 8, y1 - 10);
            
            // Risk badge
            if (det.gesture_info.risk === 'high') {
                ctx.font = 'bold 12px Arial';
                ctx.fillStyle = '#ff0000';
                ctx.fillText('⚠ HIGH RISK', x1, y2 + 15);
            }
        } else {
            // Standard detection
            color = COLORS[det.class_name] || '#00ff00';
            label = `${det.class_name}: ${(det.confidence * 100).toFixed(0)}%`;
            
            // Draw solid bounding box
            ctx.strokeStyle = color;
            ctx.lineWidth = 3;
            ctx.strokeRect(x1, y1, width, height);
            
            // Draw label background
            ctx.font = 'bold 16px Arial';
            const textWidth = ctx.measureText(label).width;
            
            ctx.fillStyle = color;
            ctx.fillRect(x1, y1 - 25, textWidth + 10, 25);
            
            // Draw label text
            ctx.fillStyle = '#000000';
            ctx.fillText(label, x1 + 5, y1 - 7);
        }
    });
}

// ============================================================
// VIDEO FILE FUNCTIONS
// ============================================================

function initializeVideoDropZone() {
    const videoDropZone = document.getElementById('videoDropZone');
    const videoInput = document.getElementById('videoInput');
    
    if (videoDropZone) {
        videoDropZone.addEventListener('click', () => videoInput.click());
        videoDropZone.addEventListener('dragover', (e) => {
            e.preventDefault();
            videoDropZone.classList.add('drag-over');
        });
        videoDropZone.addEventListener('dragleave', () => {
            videoDropZone.classList.remove('drag-over');
        });
        videoDropZone.addEventListener('drop', (e) => {
            e.preventDefault();
            videoDropZone.classList.remove('drag-over');
            if (e.dataTransfer.files.length > 0) {
                loadVideo(e.dataTransfer.files[0]);
            }
        });
    }
    
    if (videoInput) {
        videoInput.addEventListener('change', (e) => {
            if (e.target.files[0]) loadVideo(e.target.files[0]);
        });
    }
}

function loadVideo(file) {
    if (!file.type.startsWith('video/')) {
        alert('Please select a valid video file');
        return;
    }
    
    const url = URL.createObjectURL(file);
    videoElement.src = url;
    videoElement.srcObject = null;
    
    videoElement.onloadedmetadata = () => {
        videoElement.style.display = 'block';
        overlayCanvas.style.display = 'block';
        overlayCanvas.width = videoElement.videoWidth;
        overlayCanvas.height = videoElement.videoHeight;
        placeholder.style.display = 'none';
        
        document.getElementById('videoControls').style.display = 'flex';
        document.getElementById('videoFileName').textContent = file.name;
        document.getElementById('videoDropZone').style.display = 'none';
    };
}

function playVideo() {
    if (videoElement.src) {
        videoElement.play();
        isWebcamRunning = true; // Reuse webcam detection loop
        startDetectionLoop();
    }
}

function pauseVideo() {
    videoElement.pause();
    isWebcamRunning = false;
}
