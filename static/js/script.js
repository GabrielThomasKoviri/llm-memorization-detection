// static/script.js
document.addEventListener('DOMContentLoaded', () => {
    // --- Get all your HTML elements ---
    const textInput = document.getElementById('text-input');
    const fileInput = document.getElementById('file-input');
    const checkBtn = document.getElementById('check-btn');
    const resultsContainer = document.getElementById('result-area'); 
    const spinner = document.getElementById('spinner');
    const errorMessage = document.getElementById('error-message');

    // --- Modal elements (for fullscreen) ---
    const fullscreenModal = document.getElementById('fullscreen-modal');
    const fullscreenContent = document.getElementById('fullscreen-content');
    const exitFullscreenBtn = document.getElementById('exit-fullscreen-btn');
    
    // --- Input clear logic ---
    textInput.addEventListener('input', () => { if (fileInput.value) fileInput.value = ''; });
    fileInput.addEventListener('change', () => { if (textInput.value) textInput.value = ''; });

    // --- Main check button logic ---
    checkBtn.addEventListener('click', async () => {
        const formData = new FormData();
        if (fileInput.files.length > 0) {
            formData.append('file', fileInput.files[0]);
        } else if (textInput.value.trim() !== '') {
            formData.append('text', textInput.value);
        } else {
            showError('Please enter text or select a file.');
            return;
        }

        showSpinner(true);
        clearResults();
        showError(null); 

        try {
            const response = await fetch('/detect', {
                method: 'POST',
                body: formData
            });

            if (!response.ok) {
                const err = await response.json();
                throw new Error(err.error || 'Server error');
            }

            const results = await response.json();

            if (results.length === 0) {
                showError('No results found.');
                return;
            }

            resultsContainer.classList.remove('hidden');
            resultsContainer.innerHTML = ''; 
            
            for (const result of results) {
                const resultCard = buildResultCard(result);
                resultsContainer.appendChild(resultCard);
            }

        } catch (error) {
            showError(error.message);
        } finally {
            showSpinner(false);
            fileInput.value = null;
            textInput.value = '';
        }
    });

    /**
     * Build the Result Card HTML
     */
    function buildResultCard(result) {
        const isMemorized = result.is_memorized;
        const card = document.createElement('div');
        card.className = 'result-card'; 
        if (isMemorized) {
            card.className = 'result-card memorized'; 
            card.style.borderLeftColor = '#e74c3c'; 
        } else {
             card.className = 'result-card not-memorized';
             card.style.borderLeftColor = '#2ecc71';
        }

        const title = document.createElement('h2');
        const details = document.createElement('div');
        details.className = 'result-details';
        const score = document.createElement('p');
        score.innerHTML = `<strong>Similarity Score:</strong> <span>${(result.similarity_score * 100).toFixed(2)}%</span>`;
        const method = document.createElement('p');
        method.innerHTML = `<strong>Detection Method:</strong> <span>${result.detection_method}</span>`;

        details.appendChild(score);
        details.appendChild(method);

        if (isMemorized) {
            title.textContent = `🚨 ${result.content_type.toUpperCase()} MATCH FOUND`;
            
            const matchInfo = document.createElement('div');
            matchInfo.className = 'match-info';
            const source = document.createElement('p');
            source.innerHTML = `<strong>Matched Source:</strong> <span>${result.source_file || 'Unknown'}</span>`;
            matchInfo.appendChild(source);

            if (result.content_type === 'text' || result.content_type === 'document') {
                const snippetLabel = document.createElement('p');
                snippetLabel.innerHTML = '<strong>Matched Content Snippet:</strong>';
                matchInfo.appendChild(snippetLabel);
                const snippet = document.createElement('blockquote');
                snippet.textContent = result.intersecting_content || 'N/A';
                matchInfo.appendChild(snippet);

            } else if (result.content_type === 'image') {
                const imgContainer = document.createElement('div');
                imgContainer.className = 'matched-image-container';
                const imgLabel = document.createElement('p');
                imgLabel.innerHTML = '<strong>Matched Image:</strong>';
                imgContainer.appendChild(imgLabel);
                const imgUrl = `/get_image_match?file=${encodeURIComponent(result.source_file)}&xref=${result.source_xref}`;
                const img = document.createElement('img');
                img.src = imgUrl;
                img.alt = 'Matched Training Data Image';
                img.classList.remove('hidden'); 
                imgContainer.appendChild(img);
                
                if (result.source_page) {
                     const pageInfo = document.createElement('p');
                     pageInfo.innerHTML = `(Found on page ${result.source_page} of source file)`;
                     imgContainer.appendChild(pageInfo);
                }
                matchInfo.appendChild(imgContainer);
            }
            
            details.appendChild(matchInfo);

            const viewBtn = document.createElement('button');
            viewBtn.textContent = 'View Full Screen';
            viewBtn.addEventListener('click', () => {
                let content = '';
                if (result.content_type === 'text' || result.content_type === 'document') {
                    // FIXED: Added style to force black text on white background
                    content = `<pre style="color: #333; background-color: #fff; padding: 1em; border-radius: 4px;">${escapeHTML(result.intersecting_content || 'N/A')}</pre>`;
                } else if (result.content_type === 'image') {
                    const imgUrl = `/get_image_match?file=${encodeURIComponent(result.source_file)}&xref=${result.source_xref}`;
                    content = `<img src="${imgUrl}" alt="Matched image">`;
                }
                openFullscreenModal(content, result.source_file);
            });
            details.appendChild(viewBtn);

            // --- Block/Delete Buttons ---
            const buttonContainer = document.createElement('div');
            buttonContainer.className = 'action-buttons';
            const blockBtn = document.createElement('button');
            blockBtn.textContent = 'Block';
            blockBtn.className = 'block-btn';
            const deleteBtn = document.createElement('button');
            deleteBtn.textContent = 'Delete';
            deleteBtn.className = 'delete-btn'; 

            [blockBtn, deleteBtn].forEach(btn => {
                btn.addEventListener('click', async () => {
                    const hashToBlock = result.content_hash;
                    if (!hashToBlock) { alert('Error: Could not find hash to block.'); return; }
                    if (confirm(`Block this content?\nHash: ${hashToBlock.substring(0, 20)}...`)) {
                        if (await blockContent(hashToBlock)) {
                            card.style.transition = 'opacity 0.5s';
                            card.style.opacity = '0.3';
                            card.innerHTML = `<h3>Blocked Content</h3><p>Blocked for this session.</p>`;
                        } else {
                            alert('Failed to block content.');
                        }
                    }
                });
            });
            buttonContainer.appendChild(blockBtn);
            buttonContainer.appendChild(deleteBtn);
            details.appendChild(buttonContainer); 
            
        } else {
            title.textContent = `✅ No ${result.content_type.toUpperCase()} Match Found`;
        }

        card.appendChild(title);
        card.appendChild(details);
        return card;
    }
    
    // --- API Calls & Helpers ---
    async function blockContent(contentHash) {
        try {
            const response = await fetch('/block', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ content_hash: contentHash }),
            });
            const data = await response.json();
            if (!response.ok) throw new Error(data.error || 'Server error');
            return true;
        } catch (error) {
            console.error(error);
            return false;
        }
    }

    function openFullscreenModal(content, titleText) {
        fullscreenContent.innerHTML = content;
        fullscreenModal.querySelector('h2 span').textContent = titleText || 'Matched Content';
        fullscreenModal.classList.remove('hidden');
        document.body.style.overflow = 'hidden';
    }

    exitFullscreenBtn.addEventListener('click', () => {
        fullscreenModal.classList.add('hidden');
        document.body.style.overflow = 'auto';
        fullscreenContent.innerHTML = '';
    });

    function showSpinner(show) { spinner.classList.toggle('hidden', !show); }
    function showError(message) { 
        if (message) { errorMessage.textContent = message; errorMessage.classList.remove('hidden'); } 
        else { hideError(); } 
    }
    function hideError() { errorMessage.textContent = ''; errorMessage.classList.add('hidden'); }
    function clearResults() { 
        resultsContainer.innerHTML = ''; resultsContainer.classList.add('hidden'); 
        const oldTitle = document.getElementById('result-title');
        if (oldTitle) oldTitle.textContent = '';
    }
    function escapeHTML(str) {
        if (!str) return '';
        return str.replace(/[&<>"']/g, function(m) {
            return { '&': '&amp;','<': '&lt;','>': '&gt;','"': '&quot;',"'": '&#039;' }[m];
        });
    }

    // --- CSS INJECTION (The Fix is Here) ---
    const style = document.createElement('style');
    style.innerHTML = `
        .result-card { border: 1px solid #ddd; border-left-width: 5px; border-radius: 4px; padding: 1.5em; margin-bottom: 1em; background: #fff; }
        .result-card h2 { margin-top: 0; font-size: 1.5em; }
        .result-card.memorized h2 { color: #e74c3c; }
        .result-card.not-memorized h2 { color: #2ecc71; }
        .result-card .match-info { margin-top: 1em; padding-top: 1em; border-top: 1px dashed #eee; }
        .result-card blockquote { font-family: monospace; background: #f4f4f4; padding: 1em; border-radius: 4px; white-space: pre-wrap; word-wrap: break-word; margin-left: 0; border-left: 3px solid #ccc; }
        .result-card img { max-width: 100%; height: auto; border: 1px solid #ddd; border-radius: 4px; margin-top: 0.5em; }
        .result-card button { background-color: #7f8c8d; color: white; border: none; border-radius: 4px; padding: 8px 12px; cursor: pointer; margin-top: 1em; }
        .action-buttons { margin-top: 1em; display: flex; gap: 10px; }
        .block-btn { background-color: #f39c12; color: white; padding: 8px 12px; border: none; border-radius: 4px; cursor: pointer; font-weight: bold; }
        .delete-btn { background-color: #e74c3c; color: white; padding: 8px 12px; border: none; border-radius: 4px; cursor: pointer; font-weight: bold; }

        /* --- FIXED FULLSCREEN STYLES --- */
        .fullscreen-modal {
            position: fixed; top: 0; left: 0; width: 100vw; height: 100vh;
            background: rgba(0, 0, 0, 0.9); z-index: 1000;
            display: flex; flex-direction: column;
        }
        .fullscreen-modal.hidden { display: none; }
        .modal-header {
            background: #fff; padding: 15px; display: flex;
            justify-content: space-between; align-items: center;
            border-bottom: 1px solid #ddd;
        }
        .modal-header h2 { margin: 0; font-size: 1.2em; color: #333; }
        
        /* === CHANGED RULES ARE HERE === */
/* === CHANGED RULES ARE HERE === */
        #exit-fullscreen-btn {
            background-color: #e74c3c; /* Red for exit */
            color: white;
            border: none;
            padding: 20px 10px; /* CHANGED: Was 10px 20px */
            font-size: 2.0em; /* ADDED: Reduced font size */
            font-weight: 500; /* CHANGED: Was bold */
            border-radius: 5px;
            cursor: pointer;
            margin-left: 800px; /* Reset margin */
        }
        #exit-fullscreen-btn:hover { background-color: #c0392b; }

        .fullscreen-content {
            padding: 20px; flex-grow: 1; overflow-y: auto;
            text-align: left; /* CHANGED: Was 'center' */
        }
        
        /* ADDED: New rule to increase font size for text */
        .fullscreen-content pre {
            font-size: 1.2em;
            white-space: pre-wrap;
            word-wrap: break-word;
        }

        .fullscreen-content img { max-width: 95%; height: auto; border: 1px solid #555; }
    `;
    document.head.appendChild(style);
});