// src/Game.js

// Preserve methods if Brython initialized aiBridge before Game.js executed.
const existingBridge = window.aiBridge || {};
window.aiBridge = {
    isAiEnabled: false,
    isReady: false,
    decide: () => false,
    reportDead: () => {},
    getGen: () => 1,
    getAlive: () => 0,
    getBest: () => 0,
    nextGen: () => {},
    reset: () => {},
    updateConfig: () => {},
    ...existingBridge
};

// ---------------- IMPORTS ----------------
import { Bird } from './Bird.js';
import {
    updatePipes,
    getScore,
    pipeWidth,
    pipeGap,
    getPipes,
    resetScore,
    resetPipes,
    drawPipe,
    setPipeGap,
    setPipeFrequency,
    setPipeSpeed
} from './Pipes.js';
import { isColliding } from './utils.js';

// ---------------- INITIALIZATION ----------------
const canvas = document.getElementById('canvas'); // getting canvas element
const ctx = canvas.getContext('2d'); // 2D drawing context
const pauseOverlay = document.getElementById('pause-overlay');
const configPanel = document.getElementById('config-panel');

let isPaused = false;
let isTraining = false;
let popSize = 50;

window.gameConfig = {
    gravity: 0.125,
    jumpPower: 3.8,
    showHitboxes: false
};

// ---------------- GAME STATES ----------------
const gameState = {
    ready: 0,
    start: 1,
    game_over: 2
};

let currentState = gameState.ready;
let isRestarting = false;
let hasNewHighScore = false;

// Load High Score from browser storage, default to 0 if none is found
let highScore = Number(localStorage.getItem('flappyHighScore') || 0);

// --- Game Over Screen Animation Variables ---
let gameOverScreenSpeed = 8;        // Speed of the slide-in animation
let gameOverFloatOffset = 0;        // For the subtle floating effect
let gameOverFloatSpeed = 0.003;     // Speed of the floating sine wave
let gameOverFloatAmplitude = 3;     // How much it floats up/down

let gameOverScreenXOffset = canvas.width / 2; // Start half a screen width to the right
let gameOverScreenTargetOffset = 0;           // Target is 0 offset (centered)

// Setting background image
const backgroundImage = new Image();
// NOTE: Paths are relative to index.html when served by the browser
backgroundImage.src = 'assets/images/flappy-bg.jpg';

// Instantiate the Bird object(s)
let birds = [];

function spawnBirds(count) {
    birds = [];
    for (let i = 0; i < count; i++) {
        birds.push(new Bird(
            100, canvas.height / 2, 10, '#FF0000', 40, 30,
            () => currentState, gameState, 'assets/images/flappy-bird.png'
        ));
    }
}

function resetBirds() {
    birds.forEach(b => {
        b.dead = false;
        b.y = canvas.height / 2;
        b.velocity = 0;
        b.rotation = 0;
    });
}

function resetSimulationState() {
    resetPipes();
    resetScore();
    resetBirds();
    hasNewHighScore = false;
    gameOverScreenXOffset = canvas.width / 2;
    gameOverFloatOffset = 0;
}

function getAiConfigFromUI() {
    const popSlider = document.getElementById('pop-slider');
    const mutateSlider = document.getElementById('mutate-slider');
    const stagSlider = document.getElementById('stag-slider');

    return {
        popSize: popSlider ? parseInt(popSlider.value, 10) : popSize,
        mutationRate: mutateSlider ? parseFloat(mutateSlider.value) : 0.1,
        maxStaleness: stagSlider ? parseInt(stagSlider.value, 10) : 15
    };
}

function updateAiStatsUI() {
    const genEl = document.getElementById('gen-val');
    const aliveEl = document.getElementById('alive-val');
    const popTotalEl = document.getElementById('pop-total-val');
    const bestEl = document.getElementById('best-val');

    if (genEl) genEl.innerText = window.aiBridge.getGen();
    if (aliveEl) {
        const aliveFromBridge = window.aiBridge.getAlive();
        const aliveLocal = birds.filter(b => !b.dead).length;
        aliveEl.innerText = Math.min(aliveFromBridge, aliveLocal);
    }
    if (popTotalEl) popTotalEl.innerText = popSize;
    if (bestEl && typeof window.aiBridge.getBest === 'function') {
        bestEl.innerText = window.aiBridge.getBest();
    }
}

spawnBirds(1);

function toggleSettings(lock) {
    isTraining = lock;
    const inputs = document.querySelectorAll('#config-panel input');
    const groups = document.querySelectorAll('#config-panel .control-group');
    const startBtn = document.getElementById('ai-start-btn');
    const stopBtn = document.getElementById('ai-stop-btn');

    inputs.forEach(input => {
        input.disabled = lock;
    });
    groups.forEach(group => {
        group.classList.toggle('locked', lock);
    });

    if (startBtn && stopBtn) {
        if (lock) {
            startBtn.style.display = 'none';
            stopBtn.style.display = 'block';
        } else {
            startBtn.style.display = 'block';
            stopBtn.style.display = 'none';
        }
    }
}

// Button Listeners
const aiStartBtn = document.getElementById('ai-start-btn');
const aiStopBtn = document.getElementById('ai-stop-btn');

function syncAiReadinessUI() {
    if (!aiStartBtn) return;
    const ready = Boolean(window.aiBridge && window.aiBridge.isReady);
    aiStartBtn.disabled = !ready || isTraining;
    aiStartBtn.innerText = ready ? 'START TRAINING' : 'LOADING AI...';
}

syncAiReadinessUI();
window.addEventListener('aiBridgeReady', () => {
    syncAiReadinessUI();
    if (window.aiBridge.isAiEnabled && typeof window.aiBridge.reset === 'function') {
        window.aiBridge.reset(getAiConfigFromUI());
        updateAiStatsUI();
    }
});

if (aiStartBtn) {
    aiStartBtn.addEventListener('click', () => {
        if (!window.aiBridge || !window.aiBridge.isReady) return;
        aiStartBtn.blur();
        isPaused = false;
        if (pauseOverlay) pauseOverlay.style.display = 'none';

        const cfg = getAiConfigFromUI();
        popSize = cfg.popSize;
        spawnBirds(popSize);
        resetSimulationState();

        if (typeof window.aiBridge.reset === 'function') {
            window.aiBridge.reset(cfg);
        }

        toggleSettings(true);
        updateAiStatsUI();
        currentState = gameState.start;
    });
}

if (aiStopBtn) {
    aiStopBtn.addEventListener('click', () => {
        aiStopBtn.blur();
        toggleSettings(false);
        syncAiReadinessUI();
        resetSimulationState();
        updateAiStatsUI();
        currentState = gameState.ready;
    });
}

// --- Pause Logic ---
if (configPanel) {
    configPanel.addEventListener('mousedown', (e) => {
        if (e.target.closest('#ai-start-btn, #ai-stop-btn')) return;
        isPaused = true;
        if (pauseOverlay) pauseOverlay.style.display = 'flex';
    });
}

canvas.addEventListener('mousedown', () => {
    isPaused = false;
    if (pauseOverlay) pauseOverlay.style.display = 'none';
});

// ---------------- SLIDER & TOGGLE LISTENERS ----------------
function setupControlListeners() {
    const speedSlider = document.getElementById('speed-slider');
    const speedVal = document.getElementById('speed-val');
    if (speedSlider) {
        speedSlider.addEventListener('input', (e) => {
            const val = parseInt(e.target.value, 10);
            if (speedVal) speedVal.innerText = `${val}x`;
            setPipeSpeed(val);
        });
    }

    const gapSlider = document.getElementById('gap-slider');
    const gapVal = document.getElementById('gap-val');
    if (gapSlider) {
        gapSlider.addEventListener('input', (e) => {
            const val = parseInt(e.target.value, 10);
            if (gapVal) gapVal.innerText = val;
            setPipeGap(val);
        });
    }

    const freqSlider = document.getElementById('freq-slider');
    const freqVal = document.getElementById('freq-val');
    if (freqSlider) {
        freqSlider.addEventListener('input', (e) => {
            const val = parseInt(e.target.value, 10);
            if (freqVal) freqVal.innerText = val;
            setPipeFrequency(val);
        });
    }

    const gravitySlider = document.getElementById('gravity-slider');
    const gravityVal = document.getElementById('gravity-val');
    if (gravitySlider) {
        gravitySlider.addEventListener('input', (e) => {
            const val = parseFloat(e.target.value);
            window.gameConfig.gravity = val;
            if (gravityVal) gravityVal.innerText = val.toFixed(3);
        });
    }

    const jumpSlider = document.getElementById('jump-slider');
    const jumpVal = document.getElementById('jump-val');
    if (jumpSlider) {
        jumpSlider.addEventListener('input', (e) => {
            const val = parseFloat(e.target.value);
            window.gameConfig.jumpPower = val;
            if (jumpVal) jumpVal.innerText = val.toFixed(1);
        });
    }

    const hitboxToggle = document.getElementById('hitbox-toggle');
    const hitboxVal = document.getElementById('hitbox-val');
    if (hitboxToggle) {
        hitboxToggle.addEventListener('change', (e) => {
            window.gameConfig.showHitboxes = e.target.checked;
            if (hitboxVal) hitboxVal.innerText = e.target.checked ? 'ON' : 'OFF';
        });
    }

    const popSlider = document.getElementById('pop-slider');
    const popVal = document.getElementById('pop-val');
    const popTotalVal = document.getElementById('pop-total-val');
    if (popSlider) {
        popSlider.addEventListener('input', (e) => {
            popSize = parseInt(e.target.value, 10);
            if (popVal) popVal.innerText = popSize;
            if (popTotalVal) popTotalVal.innerText = popSize;
            if (window.aiBridge.isAiEnabled && !isTraining) {
                spawnBirds(popSize);
                if (typeof window.aiBridge.reset === 'function') {
                    window.aiBridge.reset(getAiConfigFromUI());
                }
                updateAiStatsUI();
            }
        });
    }

    const mutateSlider = document.getElementById('mutate-slider');
    const mutateVal = document.getElementById('mutate-val');
    if (mutateSlider) {
        mutateSlider.addEventListener('input', (e) => {
            const val = parseFloat(e.target.value);
            if (mutateVal) mutateVal.innerText = val.toFixed(2);
            if (typeof window.aiBridge.updateConfig === 'function') {
                window.aiBridge.updateConfig({ mutationRate: val });
            }
        });
    }

    const stagSlider = document.getElementById('stag-slider');
    const stagVal = document.getElementById('stag-val');
    if (stagSlider) {
        stagSlider.addEventListener('input', (e) => {
            const val = parseInt(e.target.value, 10);
            if (stagVal) stagVal.innerText = val;
            if (typeof window.aiBridge.updateConfig === 'function') {
                window.aiBridge.updateConfig({ maxStaleness: val });
            }
        });
    }
}

setupControlListeners();

window.addEventListener('gameStart', (e) => {
    const mode = e.detail.mode;
    console.log(`${mode.toUpperCase()} Mode Activated`);

    // 1. Configure AI Bridge
    window.aiBridge.isAiEnabled = (mode === 'ai');

    // 2. UI Updates
    const aiStats = document.getElementById('ai-stats-display');
    if (aiStats) aiStats.style.display = (mode === 'ai') ? 'block' : 'none';

    // 3. Population Management
    const cfg = getAiConfigFromUI();
    popSize = cfg.popSize;
    const count = (mode === 'ai') ? popSize : 1;
    spawnBirds(count);
    resetSimulationState();
    toggleSettings(false);

    if (mode === 'ai' && window.aiBridge.isReady && typeof window.aiBridge.reset === 'function') {
        window.aiBridge.reset(cfg);
    }
    syncAiReadinessUI();
    updateAiStatsUI();

    // 4. Start in ready state
    currentState = gameState.ready;
});

// ---------------- INPUT HANDLING ----------------
window.addEventListener('keydown', (e) => {
    if (e.code === 'Space') {
        e.preventDefault();
        if (window.aiBridge.isAiEnabled) return;

        // if ready --> play
        if (currentState === gameState.ready) {
            currentState = gameState.start;
        }
        // if playing --> flap manual bird
        else if (currentState === gameState.start) {
            if (birds[0]) birds[0].triggerFlapAction();
        }
        // if game over --> restart game cleanly
        else if (currentState === gameState.game_over) {
            resetSimulationState();
            isRestarting = true;
            currentState = gameState.ready;
        }
    }
});

canvas.addEventListener('touchstart', (e) => {
    e.preventDefault();
    if (window.aiBridge.isAiEnabled) return;

    // 1. If ready, start the game
    if (currentState === gameState.ready) {
        currentState = gameState.start;
    }
    // 2. If playing, flap the bird
    else if (currentState === gameState.start) {
        if (birds[0]) birds[0].triggerFlapAction();
    }
    // 3. If game over, restart the game cleanly
    else if (currentState === gameState.game_over) {
        resetSimulationState();
        isRestarting = true;
        currentState = gameState.ready;
    }
});

// --- WINDOW AND INITIAL DRAWING HANDLERS ---
function initialDraw() {
    ctx.drawImage(backgroundImage, 0, 0, canvas.width, canvas.height);
}

backgroundImage.onload = function () {
    initialDraw();
    gameloop(); // Start the loop once the background is loaded
};

// Functions for different screens
function drawCenteredText(text, size, offsetY = 0) {
    ctx.font = `${size}px 'Press Start 2P', monospace`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";

    ctx.strokeStyle = "black";
    ctx.lineWidth = 4;
    ctx.strokeText(text, canvas.width / 2, canvas.height / 2 + offsetY);

    ctx.fillStyle = "white";
    ctx.fillText(text, canvas.width / 2, canvas.height / 2 + offsetY);
}

// "Press SPACE to start" screen
function drawStartScreen(bird) {
    drawCenteredText("FLAPPY BIRD", 28, -120);

    ctx.font = "15px 'Press Start 2P', monospace";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";

    ctx.strokeStyle = "black";
    ctx.lineWidth = 4;
    ctx.strokeText("HIGH SCORE: " + highScore, canvas.width / 2, 180);

    ctx.fillStyle = "#FFDD00";
    ctx.fillText("HIGH SCORE: " + highScore, canvas.width / 2, 180);

    const bounceAmplitude = 5;
    const bounceSpeed = 0.005;
    const bounceOffset = Math.sin(Date.now() * bounceSpeed) * bounceAmplitude;
    const readyY = canvas.height / 2 - 20 + bounceOffset;

    bird.y = readyY;
    bird.draw(ctx);
    drawBirdHitbox(ctx, bird);
    drawPipeHitboxes(ctx, getPipes());

    if (window.aiBridge.isAiEnabled) {
        drawCenteredText("Press START TRAINING", 14, readyY - canvas.height / 2 + 70);
    } else {
        drawCenteredText("TAP TO FLAP", 20, readyY - canvas.height / 2 + 60);
        drawCenteredText("Press SPACE to begin", 15, canvas.height / 2 - 50);
    }
}

// Game Over screen
function drawGameOverScreen() {
    const finalScore = getScore();
    const currentYOffset = gameOverFloatOffset;

    const drawAnimatedText = (text, size, relativeY) => {
        ctx.font = `${size}px 'Press Start 2P', monospace`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";

        const finalX = canvas.width / 2 + gameOverScreenXOffset;
        const finalY = canvas.height / 2 + relativeY + currentYOffset;

        ctx.strokeStyle = "black";
        ctx.lineWidth = 4;
        ctx.strokeText(text, finalX, finalY);

        ctx.fillStyle = "white";
        ctx.fillText(text, finalX, finalY);
    };

    drawAnimatedText("GAME OVER", 28, -80);

    if (hasNewHighScore) {
        drawAnimatedText("NEW HIGH SCORE!", 20, -20);
    } else {
        drawAnimatedText(`Score: ${finalScore}`, 25, -20);
    }

    drawAnimatedText(`Best: ${highScore}`, 25, 30);
    drawAnimatedText("Press SPACE to restart", 14, 90);
}

// Show score while playing
function drawScore() {
    const currentScore = getScore();
    ctx.fillStyle = "white";
    ctx.font = "18px 'Press Start 2P', monospace";
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillText(`Score: ${currentScore}`, 10, 10);
}

function drawBirdHitbox(ctx, bird) {
    if (!window.gameConfig.showHitboxes || !bird) return;
    const box = typeof bird.getHitbox === 'function'
        ? bird.getHitbox()
        : {
            left: bird.x - bird.width / 2,
            top: bird.y - bird.height / 2,
            width: bird.width,
            height: bird.height
        };
    ctx.strokeStyle = "red";
    ctx.lineWidth = 2;
    ctx.strokeRect(box.left, box.top, box.width, box.height);
}

function drawPipeHitboxes(ctx, pipes) {
    if (!window.gameConfig.showHitboxes) return;
    ctx.strokeStyle = "red";
    ctx.lineWidth = 2;
    pipes.forEach(pipe => {
        const topPipeEnd = pipe.center - (pipeGap / 2);
        const bottomPipeStart = pipe.center + (pipeGap / 2);
        ctx.strokeRect(pipe.x, 0, pipeWidth, topPipeEnd);
        ctx.strokeRect(pipe.x, bottomPipeStart, pipeWidth, canvas.height - bottomPipeStart);
    });
}

// ---------------- GAME LOOP ---------------
function gameloop() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(backgroundImage, 0, 0, canvas.width, canvas.height);

    if (!isPaused) {
        switch (currentState) {
            case gameState.ready:
                if (isRestarting) {
                    resetSimulationState();
                    isRestarting = false;
                }
                if (birds.length > 0) {
                    drawStartScreen(birds[0]);
                }
                break;

            case gameState.start:
                let allDead = true;
                const pipes = getPipes();
                const currentScore = getScore();
                const refBird = birds[0];
                const refLeft = refBird
                    ? (typeof refBird.getHitbox === 'function' ? refBird.getHitbox().left : refBird.x - refBird.width / 2)
                    : 0;
                const nextPipe = refBird
                    ? pipes.find(p => p.x + pipeWidth > refLeft)
                    : undefined;

                birds.forEach((b, index) => {
                    if (b.dead) return;
                    allDead = false;

                    // 1. AI Decision Making (use fallback target before first pipe spawns)
                    const targetPipeX = nextPipe ? nextPipe.x : canvas.width;
                    const targetPipeCenter = nextPipe ? nextPipe.center : canvas.height / 2;

                    if (window.aiBridge.isAiEnabled) {
                        const data = {
                            birdY: b.y,
                            distToPipe: targetPipeX - b.x,
                            pipeCenter: targetPipeCenter,
                            velocity: b.velocity,
                            canvasHeight: canvas.height,
                            canvasWidth: canvas.width,
                            score: currentScore
                        };
                        if (window.aiBridge.decide(data, index)) {
                            b.triggerFlapAction();
                        }
                    }

                    // 2. Physics and Collision
                    b.update();
                    if (isColliding(b, pipes, canvas.height)) {
                        b.dead = true;
                        if (window.aiBridge.isAiEnabled && typeof window.aiBridge.reportDead === 'function') {
                            const box = b.getHitbox();
                            const hitBoundary = (box.top < 0) || (box.bottom > canvas.height);
                            window.aiBridge.reportDead(
                                index,
                                currentScore,
                                targetPipeCenter - b.y,
                                hitBoundary
                            );
                        }
                    }

                    // 3. Drawing
                    b.draw(ctx);
                    drawBirdHitbox(ctx, b);
                });

                // 4. World Update (Move & draw pipes)
                if (refBird) {
                    updatePipes(ctx, canvas.width, canvas.height, refBird);
                }
                drawPipeHitboxes(ctx, pipes);
                drawScore();

                // 5. AI Management (Check if everyone is dead)
                if (window.aiBridge.isAiEnabled) {
                    if (allDead) {
                        window.aiBridge.nextGen(); // Tell Python to evolve
                        resetPipes();
                        resetScore();
                        resetBirds();
                    }
                    updateAiStatsUI();
                } else if (allDead) {
                    const finalScore = getScore();
                    if (finalScore > highScore) {
                        highScore = finalScore;
                        hasNewHighScore = true;
                        localStorage.setItem('flappyHighScore', String(highScore));
                    }
                    currentState = gameState.game_over;
                }
                break;

            case gameState.game_over:
                const deadBird = birds[0];
                const pipesOnOver = getPipes();
                pipesOnOver.forEach(pipe => drawPipe(ctx, pipe, canvas.height));

                if (deadBird) {
                    if (deadBird.y + deadBird.height / 2 < canvas.height) {
                        deadBird.update();
                    }
                    deadBird.draw(ctx);
                    drawBirdHitbox(ctx, deadBird);
                }
                drawPipeHitboxes(ctx, pipesOnOver);

                if (gameOverScreenXOffset > gameOverScreenTargetOffset) {
                    gameOverScreenXOffset -= gameOverScreenSpeed;
                }
                gameOverFloatOffset = Math.sin(Date.now() * gameOverFloatSpeed) * gameOverFloatAmplitude;

                drawGameOverScreen();
                break;
        }
    }

    requestAnimationFrame(gameloop);
}
