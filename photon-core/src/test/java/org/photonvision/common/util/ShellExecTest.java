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

package org.photonvision.common.util;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledOnOs;
import org.junit.jupiter.api.condition.OS;

@EnabledOnOs({OS.LINUX, OS.MAC})
public class ShellExecTest {
    @Test
    public void runsAPosixCommandLineThroughSh() throws Exception {
        var shell = new ShellExec(true, false);
        assertEquals(0, shell.executeBashCommand("x=1; [ \"$x\" = 1 ] && echo ok | tr o O"));
        assertEquals("Ok", shell.getOutput().strip());
    }

    @Test
    public void aMissingCommandFailsAndKeepsNoEarlierOutput() throws Exception {
        var shell = new ShellExec(true, false);
        shell.executeBashCommand("echo earlier");
        shell.executeBashCommand("styx-no-such-command-here");
        assertNotEquals(0, shell.getExitCode());
        assertEquals("", shell.getOutput());
    }
}
