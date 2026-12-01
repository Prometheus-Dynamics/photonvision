/*
 * Copyright (C) Photon Vision.
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

package org.photonvision.common.hardware.metrics;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;

import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

public class SystemMonitorRaspberryPiTest {
    @Test
    public void theFirmwaresBitsAreFoundAndDecoded(@TempDir Path sys) throws Exception {
        Path fw = Files.createDirectories(sys.resolve("platform/axi/axi:firmware"));
        Files.writeString(fw.resolve("get_throttled"), "50005\n");
        Path found = SystemMonitorRaspberryPi.findThrottled(sys.resolve("platform"));
        assertEquals(fw.resolve("get_throttled"), found);
        assertEquals("LOW VOLTAGE", SystemMonitorRaspberryPi.throttleFromKernel(found, null));
        Files.writeString(found, "0x80000\n");
        assertEquals("Prev. High Temp", SystemMonitorRaspberryPi.throttleFromKernel(found, null));
        Files.writeString(found, "0\n");
        assertEquals("None", SystemMonitorRaspberryPi.throttleFromKernel(found, null));
    }

    @Test
    public void thePi4PathAtTheTopLevelIsFound(@TempDir Path sys) throws Exception {
        Path fw = Files.createDirectories(sys.resolve("platform/soc/soc:firmware"));
        Files.writeString(fw.resolve("get_throttled"), "8\n");
        Path found = SystemMonitorRaspberryPi.findThrottled(sys.resolve("platform"));
        assertEquals("HIGH TEMP", SystemMonitorRaspberryPi.throttleFromKernel(found, null));
    }

    @Test
    public void withoutTheFirmwareTheVoltageAlarmSaysWhatItKnows(@TempDir Path sys) throws Exception {
        Files.createDirectories(sys.resolve("platform/soc"));
        assertNull(SystemMonitorRaspberryPi.findThrottled(sys.resolve("platform")));
        Path other = Files.createDirectories(sys.resolve("hwmon/hwmon0"));
        Files.writeString(other.resolve("name"), "cpu_thermal\n");
        Path volt = Files.createDirectories(sys.resolve("hwmon/hwmon1"));
        Files.writeString(volt.resolve("name"), "rpi_volt\n");
        Files.writeString(volt.resolve("in0_lcrit_alarm"), "0\n");
        Path alarm = SystemMonitorRaspberryPi.findUnderVoltage(sys.resolve("hwmon"));
        assertEquals(volt.resolve("in0_lcrit_alarm"), alarm);
        assertEquals(
                "None (checked: voltage)",
                SystemMonitorRaspberryPi.throttleFromKernel(null, alarm));
        Files.writeString(alarm, "1\n");
        assertEquals("LOW VOLTAGE", SystemMonitorRaspberryPi.throttleFromKernel(null, alarm));
    }

    @Test
    public void theThermalTripAndTheFrequencyCapAreCheckedWhenPresent(@TempDir Path sys)
            throws Exception {
        Path zone = Files.createDirectories(sys.resolve("thermal_zone0"));
        Files.writeString(zone.resolve("temp"), "33650\n");
        // A critical and an active (fan) trip are not throttling; the passive one is.
        Files.writeString(zone.resolve("trip_point_0_type"), "critical\n");
        Files.writeString(zone.resolve("trip_point_0_temp"), "110000\n");
        Files.writeString(zone.resolve("trip_point_1_type"), "active\n");
        Files.writeString(zone.resolve("trip_point_1_temp"), "50000\n");
        Files.writeString(zone.resolve("trip_point_2_type"), "passive\n");
        Files.writeString(zone.resolve("trip_point_2_temp"), "85000\n");
        Path freq = Files.createDirectories(sys.resolve("policy0"));
        Files.writeString(freq.resolve("scaling_max_freq"), "2400000\n");
        Files.writeString(freq.resolve("cpuinfo_max_freq"), "2400000\n");
        Path volt = Files.createDirectories(sys.resolve("hwmon1"));
        Files.writeString(volt.resolve("in0_lcrit_alarm"), "0\n");
        Path alarm = volt.resolve("in0_lcrit_alarm");
        assertEquals(
                "None (checked: voltage, temperature trip, frequency cap)",
                SystemMonitorRaspberryPi.throttleFromKernel(null, alarm, zone, freq));
        Files.writeString(zone.resolve("temp"), "86000\n");
        Files.writeString(freq.resolve("scaling_max_freq"), "1500000\n");
        Files.writeString(alarm, "1\n");
        assertEquals(
                "LOW VOLTAGE, HIGH TEMP, Frequency capped",
                SystemMonitorRaspberryPi.throttleFromKernel(null, alarm, zone, freq));
        // No passive or hot trip: the temperature alone is no verdict, and is not claimed checked.
        Files.delete(zone.resolve("trip_point_2_type"));
        Files.writeString(freq.resolve("scaling_max_freq"), "2400000\n");
        Files.writeString(alarm, "0\n");
        assertEquals(
                "None (checked: voltage, frequency cap)",
                SystemMonitorRaspberryPi.throttleFromKernel(null, alarm, zone, freq));
    }

    @Test
    public void withNeitherItIsNotAvailable(@TempDir Path sys) {
        assertNull(SystemMonitorRaspberryPi.findUnderVoltage(sys.resolve("absent")));
        assertEquals(
                SystemMonitorRaspberryPi.NOT_AVAILABLE,
                SystemMonitorRaspberryPi.throttleFromKernel(null, null));
    }
}
