#include <Wire.h>
#include <Adafruit_ADS1X15.h>

Adafruit_ADS1115 ads;

void setup()
{
  Serial.begin(115200);

  Wire.begin(21, 22);

  if (!ads.begin())
  {
    Serial.println("ADS1115 NOT FOUND");
    while (1);
  }

  ads.setGain(GAIN_ONE);
  ads.setDataRate(RATE_ADS1115_250SPS);

  Serial.println("ADS1115 READY");
  Serial.println("Reading A0...");
}

void loop()
{
  // readADC_SingleEnded() triggers a conversion AND blocks until it's
  // done, so removing delay(100) alone is enough to speed this up to
  // close to the 250SPS data rate set above - no newer library
  // functions needed, same call that already worked before.
  int16_t adc0 = ads.readADC_SingleEnded(0);

  float voltage = ads.computeVolts(adc0);

  Serial.print("ADC: ");
  Serial.print(adc0);

  Serial.print("   Voltage: ");
  Serial.print(voltage, 4);

  Serial.println(" V");
}
