document.addEventListener('DOMContentLoaded', () => {
    let board = null;
    let game = new Chess();

    const $status = $('#status');
    const $transcript = $('#transcript');
    const $errorMsg = $('#error-msg');
    const $micBtn = $('#micBtn');
    const $micText = $('#micText');

    function onDragStart (source, piece, position, orientation) {
        // do not pick up pieces if the game is over
        if (game.game_over()) return false;
        
        // only pick up pieces for the side to move
        if ((game.turn() === 'w' && piece.search(/^b/) !== -1) ||
            (game.turn() === 'b' && piece.search(/^w/) !== -1)) {
            return false;
        }
    }

    function onDrop (source, target) {
        // see if the move is legal
        let move = game.move({
            from: source,
            to: target,
            promotion: 'q' // NOTE: always promote to a queen for example simplicity
        });

        // illegal move
        if (move === null) return 'snapback';

        updateStatus();
    }

    // update the board position after the piece snap
    // for castling, en passant, pawn promotion
    function onSnapEnd () {
        board.position(game.fen());
    }

    function updateStatus () {
        let status = '';

        let moveColor = 'Trắng';
        if (game.turn() === 'b') {
            moveColor = 'Đen';
        }

        if (game.in_checkmate()) {
            status = `Trò chơi kết thúc, ${moveColor} bị chiếu hết.`;
        } else if (game.in_draw()) {
            status = 'Trò chơi hòa';
        } else {
            status = `Lượt của ${moveColor}`;
            if (game.in_check()) {
                status += ', ' + moveColor + ' đang bị chiếu';
            }
        }

        $status.html(status);
    }

    const config = {
        draggable: true,
        position: 'start',
        onDragStart: onDragStart,
        onDrop: onDrop,
        onSnapEnd: onSnapEnd,
        pieceTheme: 'https://chessboardjs.com/img/chesspieces/wikipedia/{piece}.png'
    };
    
    board = Chessboard('board', config);
    updateStatus();

    $('#startBtn').on('click', () => {
        game.reset();
        board.start();
        updateStatus();
        $transcript.html('');
        $errorMsg.html('');
    });

    // Voice Recognition Setup (Using Custom PhoWhisper Backend)
    let mediaRecorder = null;
    let audioChunks = [];
    let isRecording = false;

    // Yêu cầu quyền truy cập microphone
    if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
        navigator.mediaDevices.getUserMedia({ audio: true })
            .then(stream => {
                mediaRecorder = new MediaRecorder(stream);

                mediaRecorder.ondataavailable = e => {
                    if (e.data.size > 0) {
                        audioChunks.push(e.data);
                    }
                };

                mediaRecorder.onstart = () => {
                    isRecording = true;
                    audioChunks = [];
                    $micBtn.addClass('listening');
                    $micText.text('Đang Nghe...');
                    $errorMsg.html('');
                };

                mediaRecorder.onstop = () => {
                    isRecording = false;
                    $micBtn.removeClass('listening');
                    $micText.text('Đang xử lý...');
                    
                    const audioBlob = new Blob(audioChunks, { type: 'audio/webm' });
                    sendAudioToBackend(audioBlob);
                };

                $micBtn.on('click', () => {
                    if (isRecording) {
                        mediaRecorder.stop();
                    } else {
                        mediaRecorder.start();
                    }
                });
            })
            .catch(err => {
                $micBtn.prop('disabled', true);
                $micText.text('Không thể truy cập Microphone');
                $errorMsg.html(`Lỗi microphone: ${err}`);
            });
    } else {
        $micBtn.prop('disabled', true);
        $micText.text('Trình duyệt không hỗ trợ getUserMedia');
        $errorMsg.html('Vui lòng sử dụng trình duyệt hiện đại hơn.');
    }

    function sendAudioToBackend(blob) {
        const formData = new FormData();
        formData.append('audio', blob, 'recording.webm');

        fetch('/transcribe', {
            method: 'POST',
            body: formData
        })
        .then(response => response.json())
        .then(data => {
            $micText.text('Bật Mic & Đọc Nước Đi');
            
            if (data.error) {
                $errorMsg.html(`Lỗi server: ${data.error}`);
                return;
            }

            const text = data.transcript;
            $transcript.append(`<div>👤: "${text}"</div>`);

            const sourceSquare = data.source;
            const targetSquare = data.target;
            
            if (sourceSquare && targetSquare) {
                const result = game.move({
                    from: sourceSquare,
                    to: targetSquare,
                    promotion: 'q'
                });

                if (result) {
                    board.position(game.fen());
                    updateStatus();
                    $transcript.append(`<div style="color: #10b981">✅ Nước đi hợp lệ: ${sourceSquare} đến ${targetSquare}</div>`);
                } else {
                    $errorMsg.html(`Nước đi không hợp lệ (${sourceSquare} -> ${targetSquare}).`);
                    $transcript.append(`<div style="color: #f87171">❌ Nước đi không hợp lệ</div>`);
                }
            } else {
                $errorMsg.html('Không hiểu lệnh. Hãy thử lại (Ví dụ: "Tốt e2 đến e4").');
                $transcript.append(`<div style="color: #f87171">❓ LLM Không nhận dạng được tọa độ</div>`);
            }
        })
        .catch(error => {
            console.error('Error:', error);
            $micText.text('Bật Mic & Đọc Nước Đi');
            $errorMsg.html(`Lỗi kết nối server: ${error}`);
        });
    }
});
