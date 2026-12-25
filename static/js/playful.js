// The small animations around the message box: Anna peeks over it, watches what you type, thinks and hops.
// Purely decorative: the chat works the same without this file, and it stays still for "reduce motion".
(function () {
    const still = window.matchMedia('(prefers-reduced-motion: reduce)');
    const form = document.getElementById('chat-form');
    const input = document.getElementById('chat-input');
    if (!form || !input) return;
    const peek = document.getElementById('anna-peek');
    const wrap = form.closest('.composer-wrap');

    // --- eyes: follow the pointer, or the end of the text while typing ---
    let frame = 0;
    function look(x, y) {
        if (still.matches || frame) return;
        frame = requestAnimationFrame(() => {
            frame = 0;
            document.querySelectorAll('.anna-bot').forEach((bot) => {
                const box = bot.getBoundingClientRect();
                if (!box.width) return;
                const dx = x - (box.left + box.width / 2), dy = y - (box.top + box.height / 2);
                const far = Math.hypot(dx, dy) || 1, reach = Math.min(far / 60, 1) * 3;
                bot.style.setProperty('--look-x', (dx / far * reach).toFixed(2) + 'px');
                bot.style.setProperty('--look-y', (dy / far * reach).toFixed(2) + 'px');
            });
        });
    }
    if (window.matchMedia('(pointer: fine)').matches) {
        window.addEventListener('pointermove', (e) => look(e.clientX, e.clientY), { passive: true });
    }

    // --- heartbeat line: one beat for each burst of typing ---
    let beat = 0;
    input.addEventListener('input', () => {
        const box = input.getBoundingClientRect();
        look(box.left + Math.min(input.value.length * 8, box.width), box.bottom);
        form.classList.add('is-beating');
        clearTimeout(beat);
        beat = setTimeout(() => form.classList.remove('is-beating'), 1100);
    });

    // --- the placeholder types example questions until the patient starts ---
    const plain = input.placeholder;
    const examples = ['I have weakness these days…', 'Mujhe sar mein dard hai…', 'My hand hurts, what can I take?',
        'What causes a headache?', 'I can’t sleep at night…', 'Show me a cream for pimples…'];
    let turn = 0, timer = 0;
    function type(text, at, step) {
        if (document.hidden) { timer = setTimeout(() => type(text, at, step), 1500); return; }
        input.placeholder = text.slice(0, at) || '\u200b';
        if (step > 0 && at >= text.length) timer = setTimeout(() => type(text, at, -1), 2200);
        else if (step < 0 && at <= 0) timer = setTimeout(() => type(examples[turn++ % examples.length], 1, 1), 350);
        else timer = setTimeout(() => type(text, at + step, step), step > 0 ? 48 : 20);
    }
    const asked = () => document.querySelector('.chat-row-user');
    if (!still.matches && !asked()) timer = setTimeout(() => type(plain, plain.length, -1), 3000);
    function settle() { clearTimeout(timer); input.placeholder = plain; }
    still.addEventListener('change', () => { if (still.matches) settle(); });

    // --- sending, thinking, answering (events from the chat script in base.html) ---
    function mood(name, ms) {
        if (!peek) return;
        peek.dataset.mood = name;
        clearTimeout(mood.timer);
        if (ms) mood.timer = setTimeout(() => { peek.dataset.mood = ''; }, ms);
    }
    document.addEventListener('anna:sent', () => {
        settle();
        form.classList.remove('is-beating');
        if (still.matches) return;
        const button = document.getElementById('send-btn');
        for (let i = 0; i < 6; i += 1) {
            const bit = document.createElement('i');
            bit.className = 'spark';
            bit.textContent = '+';
            bit.style.setProperty('--x', ((i - 2.5) * 13).toFixed(0) + 'px');
            bit.style.setProperty('--y', (-34 - (i * 17) % 26) + 'px');
            bit.style.animationDelay = i * 25 + 'ms';
            bit.addEventListener('animationend', () => bit.remove());
            button.appendChild(bit);
        }
    });
    document.addEventListener('anna:thinking', () => { wrap.classList.add('is-thinking'); mood('thinking'); });
    document.addEventListener('anna:replied', (e) => {
        wrap.classList.remove('is-thinking');
        // No celebration next to urgent advice.
        if (e.detail && e.detail.urgent) mood('calm', 6000);
        else mood('happy', 1800);
    });
    document.addEventListener('anna:failed', () => { wrap.classList.remove('is-thinking'); mood('calm', 2500); });
})();
