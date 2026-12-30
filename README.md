# handmouse

HAND MOUSE 2
Use your hands as the mouse in any Windows program.

START
1. Extract the whole ZIP first (right-click it > Extract All).
2. Open HandMouse.exe. If Windows shows "Windows protected your PC",
   click More info > Run anyway. It appears because the app isn't signed.
3. Click Start and raise both hands, palms open, facing the camera.
4. Check LEFT and RIGHT on the picture. If they don't match your hands,
   turn on "Swap left and right".
5. The first time, a short setup learns your hands. Follow the steps on the right,
   or click Skip setup. "Redo setup" runs it again.

GESTURES (right hand moves, left hand clicks)
Move           Right hand open, move it
Precision      Right thumb on the index fingertip, other fingers open: 1/4 speed
Left click     Left palm: push toward the camera, then pull back
Double click   Push twice within a second
Right click    Left hand: fold your 4 fingers, thumb sticking OUT
Middle click   Left fist with the thumb IN, then open. Keep your right hand still.
Drag           Same left fist, keep it closed, move your right hand. Open to drop.
Scroll up      Close both hands into fists, raise them and hold
Scroll down    Close both hands into fists, lower them and hold
               Further from where you closed them = faster. Open your hands to stop.
Side button 1  Right fist, push your left palm (Back in most browsers)
Side button 2  Right fist, fold your left fingers with the thumb out (Forward)

Open your left hand again after each gesture before doing the next one.
A right fist also holds the cursor still. Left-handed? Set Cursor hand to Left
and everything above swaps sides.

COMFORT
Cursor style    Direct: the cursor is where your hand points.
                Accelerated: like a real mouse. Slow hand = precise, fast hand = far.
                To reposition your hand, close it to a fist, move it, open it again.
Elbows on desk  Moves the tracking area lower and makes it smaller.

CAMERA
Mirror camera         On: the picture looks like a mirror. Off: it looks the way
                      other people see you. Your gestures work the same either way.
Swap left and right   Only for cameras that already flip their picture.

STOP
Ctrl + Alt + H starts and stops it from any program.
Moving your real mouse always takes over straight away.

IF SOMETHING FEELS OFF
Clicks when you don't want them    Push to click > toward "firm push"
Pushes don't click                 Push to click > toward "light push"
Cursor shakes                      Steadiness > toward "steady"
Cursor feels slow to follow        Steadiness > toward "quick"
Arm gets tired / can't reach edges Hand travel > toward "small"
Cursor is off to one side          Click "Set my resting spot", hold your cursor hand
                                   where it's comfortable for 3 seconds
Right click and middle click mix   Stick your thumb well out for right click, and
                                   tuck it over your fingers for middle click and drag
fps number is orange               Turn on a light. Webcams slow down in the dark.
No camera found                    Close other camera apps, try "Camera (change)", and check
                                   Settings > Privacy & security > Camera >
                                   Let desktop apps access your camera
Doesn't work in one program        That program runs as administrator. Run
                                   HandMouse.exe as administrator too.
Cursor icon stuck as a hand        Open and close Hand Mouse once.

FINDING PROBLEMS
HandMouse.exe --record saves the hand positions (never the picture) to
%APPDATA%\HandMouse\recordings. See what was detected, from this folder:
runtime\python.exe tools\replay.py

The camera picture is processed on this PC only. Nothing is uploaded, and nothing
is recorded unless you start it with --record.
Settings are kept in %APPDATA%\HandMouse. To uninstall, delete this folder and that one.
