# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""A scatter item that leaves out the points facing away from the view."""
import math

import numpy as np
import pyqtgraph.opengl as gl
from OpenGL import GL
from OpenGL.GL import shaders
from PySide6 import QtGui, QtOpenGL

# The vertex shader is pyqtgraph's own for GLScatterPlotItem with one thing added: a point that has a normal, and
# whose normal faces away from the eye, is moved outside the view and so is not drawn. EDGE lets a point stay until
# it is a little past edge-on, so a surface seen at a glancing angle does not flicker.
EDGE = -0.15
VERTEX = """
uniform float u_scale;
uniform float u_cull;
uniform mat4 u_modelview;
uniform mat4 u_mvp;
%(in)s vec4 a_position;
%(in)s vec4 a_color;
%(in)s float a_size;
%(in)s vec3 a_normal;
%(out)s vec4 v_color;

void main() {
    gl_Position = u_mvp * a_position;
    v_color = a_color;
    gl_PointSize = a_size;
    vec4 cpos = u_modelview * a_position;
    if (u_scale != 0.0) {
        gl_PointSize /= length(cpos.xyz) * u_scale;
    }
    if (u_cull > 0.5 && dot(a_normal, a_normal) > 0.25) {
        vec3 n = normalize(mat3(u_modelview) * a_normal);
        if (dot(n, normalize(-cpos.xyz)) < %(edge)s) {
            gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        }
    }
}
"""
FRAGMENT = """
#ifdef GL_ES
precision mediump float;
#endif
%(in)s vec4 v_color;
%(declare)s
void main() {
    vec2 xy = (gl_PointCoord - 0.5) * 2.0;
    if (dot(xy, xy) <= 1.0) %(colour)s = v_color;
    else discard;
}
"""


def shader_sources(version):
    """(vertex, fragment) sources for a GLSL version line: the old words (attribute, varying) before 1.40."""
    old = "120" in version or "100" in version
    words = ({"in": "attribute", "out": "varying"}, {"in": "varying", "declare": "", "colour": "gl_FragColor"}) if old else \
            ({"in": "in", "out": "out"}, {"in": "in", "declare": "out vec4 fragColor;", "colour": "fragColor"})
    return version + VERTEX % dict(words[0], edge=repr(EDGE)), version + FRAGMENT % words[1]


class CullScatter(gl.GLScatterPlotItem):
    """GLScatterPlotItem with a normal for each point (`normal=` in setData, (N,3); a zero normal means not known):
    while `cull` is on, a point whose normal faces away from the eye is not drawn. The graphics card decides, as the
    view is turned: nothing is worked out again on the window's thread. Data set without normals is drawn whole.
    Should the shader not build on a machine, the item draws as the plain scatter item does."""
    _cull_program = None
    _cull_failed = False

    def __init__(self, **kwds):
        self.normal, self.cull, self._normal_dirty = None, True, False
        self.m_vbo_normal = QtOpenGL.QOpenGLBuffer(QtOpenGL.QOpenGLBuffer.Type.VertexBuffer)
        super().__init__(**kwds)

    def setData(self, **kwds):
        if "normal" in kwds or "pos" in kwds:               # new points without normals: none are left out
            n = kwds.pop("normal", None)
            self.normal = None if n is None else np.ascontiguousarray(n, dtype=np.float32)
            self._normal_dirty = True
        super().setData(**kwds)

    def set_cull(self, on):
        self.cull = bool(on)
        self.update()

    @classmethod
    def program(cls):
        if cls._cull_program is None and not cls._cull_failed:
            try:
                ctx = QtGui.QOpenGLContext.currentContext()
                new = ctx.format().version() >= ((3, 0) if ctx.isOpenGLES() else (3, 1))
                version = ("#version 300 es\n" if new else "#version 100\n") if ctx.isOpenGLES() else \
                          ("#version 140\n" if new else "#version 120\n")
                v, f = shader_sources(version)
                program = shaders.compileProgram(shaders.compileShader(v, GL.GL_VERTEX_SHADER),
                                                 shaders.compileShader(f, GL.GL_FRAGMENT_SHADER), validate=False)
                for loc, name in enumerate(("a_position", "a_color", "a_size", "a_normal")):
                    GL.glBindAttribLocation(program, loc, name)
                GL.glLinkProgram(program)
                cls._cull_program = program
            except Exception:
                cls._cull_failed = True
        return cls._cull_program

    def paint(self):
        usable = (self.pos is not None and self.cull and isinstance(self.normal, np.ndarray)
                  and len(self.normal) == len(self.pos))
        program = self.program() if usable else None
        if program is None:
            return super().paint()
        try:
            self._paint_culled(program)
        except Exception:                                   # this machine's GL will not have it: the plain item from now on
            type(self)._cull_failed, type(self)._cull_program = True, None
            self.dirty_bits |= type(self.dirty_bits).POSITION | type(self.dirty_bits).COLOR | type(self.dirty_bits).SIZE
            super().paint()

    def _paint_culled(self, program):
        self.setupGLState()
        view = self.view()
        scale = 0 if self.pxMode else 2.0 * math.tan(math.radians(0.5 * view.opts["fov"])) / view.width()
        for flag, vbo, arr in (("POSITION", self.m_vbo_position, self.pos), ("COLOR", self.m_vbo_color, self.color),
                               ("SIZE", self.m_vbo_size, self.size)):
            if getattr(type(self.dirty_bits), flag) in self.dirty_bits:
                self.upload_vbo(vbo, arr)
        self.dirty_bits = type(self.dirty_bits)(0)
        if self._normal_dirty:
            self.upload_vbo(self.m_vbo_normal, self.normal)
            self._normal_dirty = False
        context = QtGui.QOpenGLContext.currentContext()
        if not context.isOpenGLES():
            if context.format().profile() != QtGui.QSurfaceFormat.OpenGLContextProfile.CoreProfile:
                GL.glEnable(GL.GL_POINT_SPRITE)
            GL.glEnable(GL.GL_PROGRAM_POINT_SIZE)
        on = []
        for loc, vbo, arr, width in ((0, self.m_vbo_position, self.pos, 3), (1, self.m_vbo_color, self.color, 4),
                                     (2, self.m_vbo_size, self.size, 1), (3, self.m_vbo_normal, self.normal, 3)):
            if isinstance(arr, np.ndarray):
                vbo.bind()
                GL.glVertexAttribPointer(loc, width, GL.GL_FLOAT, False, 0, None)
                vbo.release()
                GL.glEnableVertexAttribArray(loc)
                on.append(loc)
            elif loc == 1:
                GL.glVertexAttrib4f(loc, *arr)
            else:
                GL.glVertexAttrib1f(loc, arr)
        with program:
            GL.glUniformMatrix4fv(GL.glGetUniformLocation(program, "u_mvp"), 1, False,
                                  np.array(self.mvpMatrix().data(), dtype=np.float32))
            GL.glUniformMatrix4fv(GL.glGetUniformLocation(program, "u_modelview"), 1, False,
                                  np.array(self.modelViewMatrix().data(), dtype=np.float32))
            GL.glUniform1f(GL.glGetUniformLocation(program, "u_scale"), scale)
            GL.glUniform1f(GL.glGetUniformLocation(program, "u_cull"), 1.0)
            GL.glDrawArrays(GL.GL_POINTS, 0, len(self.pos))
        for loc in on:
            GL.glDisableVertexAttribArray(loc)
