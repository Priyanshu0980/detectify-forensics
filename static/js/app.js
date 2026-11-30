(() => {
    const navToggle = document.getElementById('navToggle');
    const navLinks = document.getElementById('navLinks');
    if (navToggle && navLinks) {
        navToggle.addEventListener('click', () => {
            const isOpen = navLinks.classList.toggle('is-open');
            navToggle.setAttribute('aria-expanded', String(isOpen));
        });
    }

    const serviceStatus = document.getElementById('serviceStatus');
    const serviceStatusText = document.getElementById('serviceStatusText');
    const healthUrl = document.body.dataset.healthUrl;
    if (serviceStatus && serviceStatusText && healthUrl) {
        fetch(healthUrl, { headers: { Accept: 'application/json' } })
            .then(async (response) => {
                if (!response.ok) throw new Error(`Service check failed (${response.status}).`);
                const health = await response.json();
                if (health.status !== 'ok' || health.model_loaded !== true) {
                    throw new Error('The model service is not ready.');
                }
                serviceStatus.dataset.state = 'ready';
                serviceStatusText.textContent = health.hybrid_loaded
                    ? 'Forensic service ready'
                    : 'CNN service ready';
            })
            .catch(() => {
                serviceStatus.dataset.state = 'offline';
                serviceStatusText.textContent = 'Service unavailable';
            });
    }

    const modal = document.getElementById('imageModal');
    const modalImg = document.getElementById('modalImage');
    const modalTitle = document.getElementById('modalTitle');
    const modalDesc = document.getElementById('modalDesc');
    const modalClose = document.getElementById('modalClose');

    window.openGlassModal = (src, title, desc = '') => {
        if (!modal || !modalImg) return;
        modalImg.src = src;
        modalImg.alt = title || 'Forensic preview';
        if (modalTitle) modalTitle.textContent = title || 'Forensic Inspection';
        if (modalDesc) modalDesc.textContent = desc;
        modal.classList.add('is-open');
    };

    const closeModal = () => {
        if (modal) modal.classList.remove('is-open');
    };

    if (modalClose) modalClose.addEventListener('click', closeModal);
    if (modal) {
        modal.addEventListener('click', (event) => {
            if (event.target === modal) closeModal();
        });
    }
    document.addEventListener('keydown', (event) => {
        if (event.key === 'Escape') closeModal();
    });

    document.addEventListener('click', (event) => {
        const target = event.target.closest('[data-zoom-src]');
        if (!target) return;
        window.openGlassModal(
            target.getAttribute('data-zoom-src'),
            target.getAttribute('data-zoom-title') || 'Preview',
            target.getAttribute('data-zoom-desc') || ''
        );
    });

    const form = document.getElementById('detectorForm');
    if (!form) return;

    const dropzone = document.getElementById('dropzone');
    const fileInput = document.getElementById('fileInput');
    const previewImg = document.getElementById('dropzonePreview');
    const fileMetaPill = document.getElementById('fileMetaPill');
    const analyzeBtn = document.getElementById('analyzeBtn');
    const clearBtn = document.getElementById('clearBtn');
    const errorBanner = document.getElementById('errorBanner');
    const errorText = document.getElementById('errorText');
    const resultsSection = document.getElementById('resultsSection');
    const scanStatus = document.getElementById('scanStatus');
    const sampleButtons = Array.from(document.querySelectorAll('.sample-card'));
    const analyzeUrl = form.dataset.analyzeUrl;
    const sampleUrl = form.dataset.sampleUrl;
    let scanInProgress = false;

    const showError = (msg) => {
        if (!errorBanner || !errorText) return;
        errorText.textContent = msg;
        errorBanner.classList.remove('is-hidden');
    };

    const hideError = () => {
        if (errorBanner) errorBanner.classList.add('is-hidden');
    };

    const setAnalyzing = (active) => {
        scanInProgress = active;
        form.setAttribute('aria-busy', String(active));
        if (dropzone) dropzone.classList.toggle('is-analyzing', active);
        if (analyzeBtn) {
            analyzeBtn.disabled = active;
            analyzeBtn.textContent = active ? 'Scanning ELA, Noise & CNN...' : 'Run Forensic Scan';
        }
        if (clearBtn) clearBtn.disabled = active;
        if (fileInput) fileInput.disabled = active;
        sampleButtons.forEach((button) => {
            button.disabled = active;
            button.setAttribute('aria-busy', String(active && button.dataset.loading === 'true'));
        });
        if (scanStatus && active) {
            scanStatus.textContent = 'Analyzing image with the forensic model…';
            scanStatus.classList.add('is-active');
            scanStatus.classList.remove('is-complete');
        } else if (scanStatus && scanStatus.classList.contains('is-active')) {
            scanStatus.textContent = '';
            scanStatus.classList.remove('is-active');
        }
    };

    const readApiPayload = async (response) => {
        let payload;
        try {
            payload = await response.json();
        } catch {
            throw new Error(`Unexpected response from the analysis service (${response.status}).`);
        }
        if (!payload || typeof payload !== 'object' || Array.isArray(payload)) {
            throw new Error('The analysis service returned an invalid response.');
        }
        if (!response.ok) {
            throw new Error(payload.error || `Analysis request failed (${response.status}).`);
        }
        if (
            typeof payload.result !== 'string'
            || typeof payload.confidence !== 'number'
            || typeof payload.uploaded_image_path !== 'string'
            || typeof payload.ela_image_path !== 'string'
        ) {
            throw new Error('The analysis service returned an incomplete result.');
        }
        return payload;
    };

    const bindSplitSlider = () => {
        const range = document.getElementById('splitRange');
        const overlay = document.getElementById('splitOverlay');
        const divider = document.getElementById('splitDivider');
        const knob = document.getElementById('splitKnob');
        if (!range || !overlay || !divider || !knob) return;

        const updateSplit = (val) => {
            const pct = Math.max(0, Math.min(100, Number(val)));
            overlay.style.clipPath = `inset(0 ${100 - pct}% 0 0)`;
            divider.style.left = `${pct}%`;
            knob.style.left = `${pct}%`;
        };

        range.addEventListener('input', (e) => updateSplit(e.target.value));
        updateSplit(range.value);
    };

    bindSplitSlider();

    const modeSplitBtn = document.getElementById('modeSplitBtn');
    const modeSideBtn = document.getElementById('modeSideBtn');
    const splitCompareWrap = document.getElementById('splitCompareWrap');
    const sideBySideWrap = document.getElementById('sideBySideWrap');

    const setCompareMode = (mode) => {
        if (!splitCompareWrap || !sideBySideWrap) return;
        const isSplit = mode === 'split';
        splitCompareWrap.classList.toggle('is-hidden', !isSplit);
        sideBySideWrap.classList.toggle('is-hidden', isSplit);
        if (modeSplitBtn) modeSplitBtn.classList.toggle('active', isSplit);
        if (modeSideBtn) modeSideBtn.classList.toggle('active', !isSplit);
    };

    if (modeSplitBtn) modeSplitBtn.addEventListener('click', () => setCompareMode('split'));
    if (modeSideBtn) modeSideBtn.addEventListener('click', () => setCompareMode('side'));

    const escapeHtml = (value) => String(value ?? '')
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');

    const renderAnalysis = (data) => {
        if (!resultsSection) return;
        const badge = document.getElementById('verdictBadge');
        const title = document.getElementById('verdictTitle');
        const desc = document.getElementById('verdictDesc');
        const confVal = document.getElementById('confidenceValue');

        const aiProbLabel = document.getElementById('aiProbLabel');
        const realArtProbLabel = document.getElementById('realArtProbLabel');
        const realPhotoProbLabel = document.getElementById('realPhotoProbLabel');
        const aiProbBar = document.getElementById('aiProbBar');
        const realArtProbBar = document.getElementById('realArtProbBar');
        const realPhotoProbBar = document.getElementById('realPhotoProbBar');
        const metaChips = document.getElementById('metaChips');
        const probability = (value) => {
            const numericValue = Number(value);
            return Number.isFinite(numericValue) ? Math.min(100, Math.max(0, numericValue)) : 0;
        };

        const isAi = data.result === 'AI Generated Art';
        const isPhoto = data.result === 'Real Shot Photograph';

        if (badge) {
            badge.className = `verdict-badge ${isAi ? 'is-ai' : (isPhoto ? 'is-photo' : 'is-real')}`;
            badge.textContent = isAi
                ? 'Synthetic / AI Signature Detected'
                : (isPhoto ? 'Authentic Camera Photograph' : 'Authentic Human Artwork');
        }
        if (title) title.textContent = data.result;
        if (desc) {
            if (isAi) {
                desc.textContent = 'Multi-scale ELA, chrominance noise, and CNN activation maps detected synthetic generation signatures.';
            } else if (isPhoto) {
                desc.textContent = 'Camera sensor noise residuals, 4:2:0 chroma subsampling, and Bayer channel correlations match an authentic camera photograph.';
            } else {
                desc.textContent = 'Error Level Analysis and CNN feature maps align with authentic human painting brushstrokes and natural pigments.';
            }
        }
        if (confVal) confVal.textContent = `${probability(data.confidence)}%`;

        const aiProb = probability(data.ai_probability);
        const artProb = probability(data.real_art_probability ?? data.real_probability);
        const photoProb = probability(data.real_photo_probability);

        if (aiProbLabel) aiProbLabel.textContent = `${aiProb}%`;
        if (realArtProbLabel) realArtProbLabel.textContent = `${artProb}%`;
        if (realPhotoProbLabel) realPhotoProbLabel.textContent = `${photoProb}%`;
        if (aiProbBar) aiProbBar.style.width = `${aiProb}%`;
        if (realArtProbBar) realArtProbBar.style.width = `${artProb}%`;
        if (realPhotoProbBar) realPhotoProbBar.style.width = `${photoProb}%`;

        if (metaChips && data.metadata) {
            const m = data.metadata;
            const t = data.telemetry || {};
            const gtChip = data.sample_ground_truth
                ? `<span class="meta-chip">Ground Truth: ${escapeHtml(data.sample_ground_truth)}</span>`
                : '';
            const telemetryHtml = t.bayer_corr !== undefined
                ? `
                    <span class="meta-chip">ViT AI: ${escapeHtml(t.vit_ai)}%</span>
                    <span class="meta-chip">ELA Mean: ${escapeHtml(t.ela_mean)}</span>
                    <span class="meta-chip">Chroma Noise: ${escapeHtml(t.chroma_noise)}</span>
                    <span class="meta-chip">Bayer Corr: ${escapeHtml(t.bayer_corr)}</span>
                    <span class="meta-chip">DCT Block: ${escapeHtml(t.blockiness)}</span>
                `
                : '';
            metaChips.innerHTML = `
                <span class="meta-chip">${escapeHtml(m.dimensions)}</span>
                <span class="meta-chip">${escapeHtml(m.format)}</span>
                <span class="meta-chip">${escapeHtml(m.size_kb)} KB</span>
                ${telemetryHtml}
                ${gtChip}
            `;
        }

        const origImgSide = document.getElementById('origImgSide');
        const elaImgSide = document.getElementById('elaImgSide');
        const splitOrigImg = document.getElementById('splitOrigImg');
        const splitElaImg = document.getElementById('splitElaImg');

        if (origImgSide) {
            origImgSide.src = data.uploaded_image_path;
            origImgSide.setAttribute('data-zoom-src', data.uploaded_image_path);
        }
        if (elaImgSide) {
            elaImgSide.src = data.ela_image_path;
            elaImgSide.setAttribute('data-zoom-src', data.ela_image_path);
        }
        if (splitOrigImg) splitOrigImg.src = data.uploaded_image_path;
        if (splitElaImg) splitElaImg.src = data.ela_image_path;

        const pipelineGrid = document.getElementById('pipelineGrid');
        if (pipelineGrid && Array.isArray(data.pipeline_steps)) {
            pipelineGrid.innerHTML = data.pipeline_steps
                .map((step, idx) => {
                    const num = escapeHtml(step.step || String(idx + 1).padStart(2, '0'));
                    const name = escapeHtml(step.name);
                    const img = escapeHtml(step.image);
                    const valueHtml = step.value ? `<div class="pipeline-value">${escapeHtml(step.value)}</div>` : '';
                    const descText = escapeHtml(step.description || '');
                    return `
                        <article class="glass-card glass-card-interactive pipeline-card">
                            <div class="pipeline-top">
                                <span class="pipeline-step-num">STAGE ${num}</span>
                            </div>
                            <img
                                class="pipeline-thumb"
                                src="${img}"
                                alt="${name} preview"
                                data-zoom-src="${img}"
                                data-zoom-title="Stage ${num}: ${name}"
                                data-zoom-desc="${descText}"
                            >
                            <h3>${name}</h3>
                            <p>${descText}</p>
                            ${valueHtml}
                        </article>
                    `;
                })
                .join('');
        }

        resultsSection.classList.remove('is-hidden');
        if (scanStatus) {
            scanStatus.textContent = 'Analysis complete.';
            scanStatus.classList.remove('is-active');
            scanStatus.classList.add('is-complete');
        }
        resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
    };

    const handleFileSelection = (file) => {
        if (!file) return;
        hideError();
        if (file.size > 16 * 1024 * 1024) {
            showError('Image exceeds the 16 MB maximum upload limit.');
            fileInput.value = '';
            if (previewImg) previewImg.removeAttribute('src');
            if (dropzone) dropzone.classList.remove('has-file');
            if (fileMetaPill) fileMetaPill.textContent = 'No image selected';
            if (resultsSection) resultsSection.classList.add('is-hidden');
            if (scanStatus) scanStatus.classList.remove('is-active', 'is-complete');
            return;
        }
        const allowedExtensions = /\.(jpe?g|png|webp|bmp|tiff?)$/i;
        if (!allowedExtensions.test(file.name)) {
            showError('Unsupported image format. Choose JPG, PNG, WEBP, BMP, or TIFF.');
            fileInput.value = '';
            if (previewImg) previewImg.removeAttribute('src');
            if (dropzone) dropzone.classList.remove('has-file');
            if (fileMetaPill) fileMetaPill.textContent = 'No image selected';
            if (resultsSection) resultsSection.classList.add('is-hidden');
            if (scanStatus) scanStatus.classList.remove('is-active', 'is-complete');
            return;
        }
        if (resultsSection) resultsSection.classList.add('is-hidden');
        if (scanStatus) {
            scanStatus.textContent = '';
            scanStatus.classList.remove('is-active', 'is-complete');
        }
        const reader = new FileReader();
        reader.onerror = () => {
            showError('The selected image could not be previewed. Please choose another file.');
            fileInput.value = '';
            if (dropzone) dropzone.classList.remove('has-file');
            if (fileMetaPill) fileMetaPill.textContent = 'No image selected';
        };
        reader.onload = (e) => {
            if (previewImg) previewImg.src = e.target.result;
            if (dropzone) dropzone.classList.add('has-file');
        };
        reader.readAsDataURL(file);
        if (fileMetaPill) {
            const kb = (file.size / 1024).toFixed(1);
            fileMetaPill.textContent = `${file.name} (${kb} KB)`;
        }
    };

    if (dropzone && fileInput) {
        dropzone.addEventListener('click', () => {
            if (!scanInProgress) fileInput.click();
        });
        dropzone.addEventListener('keydown', (e) => {
            if (!scanInProgress && (e.key === 'Enter' || e.key === ' ')) {
                e.preventDefault();
                fileInput.click();
            }
        });

        ['dragenter', 'dragover'].forEach((evtName) => {
            dropzone.addEventListener(evtName, (e) => {
                e.preventDefault();
                dropzone.classList.add('is-dragover');
            });
        });

        ['dragleave', 'drop'].forEach((evtName) => {
            dropzone.addEventListener(evtName, (e) => {
                e.preventDefault();
                dropzone.classList.remove('is-dragover');
            });
        });

        dropzone.addEventListener('drop', (e) => {
            const files = e.dataTransfer?.files;
            if (files && files.length > 0) {
                fileInput.files = files;
                handleFileSelection(files[0]);
            }
        });

        fileInput.addEventListener('change', () => {
            if (fileInput.files && fileInput.files.length > 0) {
                handleFileSelection(fileInput.files[0]);
            }
        });
    }

    if (clearBtn && fileInput) {
        clearBtn.addEventListener('click', () => {
            if (scanInProgress) return;
            fileInput.value = '';
            if (previewImg) previewImg.removeAttribute('src');
            if (dropzone) dropzone.classList.remove('has-file');
            if (fileMetaPill) fileMetaPill.textContent = 'No artwork selected';
            if (resultsSection) resultsSection.classList.add('is-hidden');
            if (scanStatus) scanStatus.textContent = '';
            if (scanStatus) scanStatus.classList.remove('is-active', 'is-complete');
            hideError();
        });
    }

    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        if (scanInProgress) return;
        if (!fileInput || !fileInput.files || fileInput.files.length === 0) {
            showError('Please select or drop an image first.');
            return;
        }
        if (!analyzeUrl) {
            showError('The analysis endpoint is unavailable. Reload the page and try again.');
            return;
        }
        hideError();
        if (resultsSection) resultsSection.classList.add('is-hidden');
        setAnalyzing(true);
        const formData = new FormData();
        formData.append('file', fileInput.files[0]);

        try {
            const response = await fetch(analyzeUrl, {
                method: 'POST',
                body: formData,
            });
            const payload = await readApiPayload(response);
            renderAnalysis(payload);
        } catch (err) {
            showError(err instanceof Error ? err.message : 'Could not complete analysis.');
        } finally {
            setAnalyzing(false);
        }
    });

    sampleButtons.forEach((btn) => {
        btn.addEventListener('click', async () => {
            if (scanInProgress) return;
            const category = btn.getAttribute('data-category');
            const filename = btn.getAttribute('data-filename');
            const thumbUrl = btn.getAttribute('data-thumb');
            if (!sampleUrl || !category || !filename) {
                showError('This sample is missing the information needed for analysis.');
                return;
            }
            hideError();
            if (fileInput) fileInput.value = '';
            if (resultsSection) resultsSection.classList.add('is-hidden');
            if (previewImg && thumbUrl) previewImg.src = thumbUrl;
            if (dropzone) dropzone.classList.add('has-file');
            if (fileMetaPill) fileMetaPill.textContent = `Sample: ${filename}`;
            btn.dataset.loading = 'true';
            setAnalyzing(true);

            try {
                const response = await fetch(sampleUrl, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ category, filename }),
                });
                const payload = await readApiPayload(response);
                renderAnalysis(payload);
            } catch (err) {
                showError(err instanceof Error ? err.message : 'Sample analysis failed.');
            } finally {
                delete btn.dataset.loading;
                setAnalyzing(false);
            }
        });
    });
})();
