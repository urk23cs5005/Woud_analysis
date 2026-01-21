document.addEventListener('DOMContentLoaded', function() {
    const uploadForm = document.getElementById('upload-form');
    const loadingOverlay = document.getElementById('loading-overlay');
    const resultsContainer = document.getElementById('results-container');
    
    // List of possible medicine recommendations
    const medicineRecommendations = [
        "Neosporin Burn Relief & First-Aid Antibiotic Ointment",
        "WaterJel BurnJel",
        "Alocane Emergency Burn Gel",
        "Solarcaine Aloe Extra Burn Relief Gel",
        "Bactine Max Pain Relieving Cleansing Spray & Liquid",
        "Curad Soothe & Cool Burn Bandages",
        "Boiron Calendula Cream"
    ];
    
    if (uploadForm) {
        uploadForm.addEventListener('submit', function(e) {
            e.preventDefault();
            
            // Show loading overlay
            loadingOverlay.style.display = 'flex';
            
            // Create form data object
            const formData = new FormData(uploadForm);
            
            // Send AJAX request to server
            fetch('/upload', {
                method: 'POST',
                body: formData
            })
            .then(response => {
                if (!response.ok) {
                    throw new Error('Network response was not ok');
                }
                return response.json();
            })
            .then(data => {
                // Hide loading overlay
                loadingOverlay.style.display = 'none';
                
                if (data.error) {
                    alert('Error: ' + data.error);
                    return;
                }
                
                // Update the results
                document.getElementById('result-image').src = data.file_url;
                // Ensure healing time is displayed as an integer
                const healingDays = parseInt(data.healing_time);
                document.getElementById('healing-time').textContent = healingDays + ' days';
                
                // Update confidence bar
                const confidencePercent = Math.round(data.confidence * 100);
                document.getElementById('confidence-value').textContent = confidencePercent + '%';
                const confidenceBar = document.getElementById('confidence-bar');
                confidenceBar.style.width = confidencePercent + '%';
                confidenceBar.setAttribute('aria-valuenow', confidencePercent);
                
                // Update features
                document.getElementById('feature-size').textContent = data.features.size;
                document.getElementById('feature-color').textContent = data.features.color;
                document.getElementById('feature-texture').textContent = data.features.texture;
                
                // Generate random medicine recommendations
                const shuffledMedicines = [...medicineRecommendations].sort(() => 0.5 - Math.random());
                const selectedMedicines = shuffledMedicines.slice(0, 3);
                
                // Update medicine recommendations
                document.getElementById('medicine-1').textContent = selectedMedicines[0];
                document.getElementById('medicine-2').textContent = selectedMedicines[1];
                document.getElementById('medicine-3').textContent = selectedMedicines[2];
                
                // Show results container
                resultsContainer.style.display = 'block';
            })
            .catch(error => {
                console.error('Error:', error);
                loadingOverlay.style.display = 'none';
                alert('An error occurred while processing the image. Please try again.');
            });
        });
    }
});