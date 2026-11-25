#include <Servo.h>

// USB webcam connects to the PC. Arduino receives only normalized X,Y errors.
// Supply servos from a separate regulated source, with common Arduino GND.
Servo panServo;
Servo tiltServo;
const int PAN_PIN = 9;
const int TILT_PIN = 10;
const int DEADZONE = 80;
const int PAN_MIN = 20;
const int PAN_MAX = 160;
const int TILT_MIN = 35;
const int TILT_MAX = 145;
const int PAN_DIRECTION = 1;   // Change to -1 if camera moves opposite to target.
const int TILT_DIRECTION = -1; // Change to 1 if camera moves opposite to target.
int panAngle = 90;
int tiltAngle = 90;
int xError = 0;
int yError = 0;
unsigned long lastMessage = 0;
unsigned long lastStep = 0;
String line = "";

void setup() {
  Serial.begin(115200);
  panServo.attach(PAN_PIN);
  tiltServo.attach(TILT_PIN);
  panServo.write(panAngle);
  tiltServo.write(tiltAngle);
  line.reserve(32);
}

void loop() {
  while (Serial.available() > 0) {
    char ch = (char)Serial.read();
    if (ch == '\n') {
      int comma = line.indexOf(',');
      if (comma > 0) {
        int x = line.substring(0, comma).toInt();
        int y = line.substring(comma + 1).toInt();
        xError = constrain(x, -1000, 1000);
        yError = constrain(y, -1000, 1000);
        lastMessage = millis();
      }
      line = "";
    } else if (ch != '\r' && line.length() < 30) {
      line += ch;
    }
  }
  unsigned long now = millis();
  if (now - lastMessage > 500) { xError = 0; yError = 0; }
  if (now - lastStep >= 40) {
    lastStep = now;
    int panStep = abs(xError) <= DEADZONE ? 0 : constrain(abs(xError) / 250, 1, 3);
    int tiltStep = abs(yError) <= DEADZONE ? 0 : constrain(abs(yError) / 250, 1, 3);
    panAngle = constrain(panAngle + PAN_DIRECTION * (xError < 0 ? -panStep : panStep), PAN_MIN, PAN_MAX);
    tiltAngle = constrain(tiltAngle + TILT_DIRECTION * (yError < 0 ? -tiltStep : tiltStep), TILT_MIN, TILT_MAX);
    panServo.write(panAngle);
    tiltServo.write(tiltAngle);
  }
}
