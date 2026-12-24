/* CPython-only preflight for lossless JSON encoding. No target/game access. */
#ifdef HONOR_GIL313_STANDALONE
/* Optional Windows DLL when the SDK/UCRT development headers are absent.
 * The wrapper verifies CPython 3.13, GIL, 64-bit and this object prefix.
 * The prefix matches the installed CPython 3.13 Include/object.h. */
typedef long long Py_ssize_t;
typedef unsigned long long size_t;
typedef struct _typeobject PyTypeObject;
typedef struct _object { long long ob_refcnt; PyTypeObject *ob_type; } PyObject;
#define API __declspec(dllimport)
API extern PyTypeObject PyBool_Type, PyUnicode_Type, PyLong_Type, PyFloat_Type;
API extern PyTypeObject PyDict_Type, PyList_Type, PyTuple_Type;
API extern PyObject _Py_NoneStruct;
API int PyType_IsSubtype(PyTypeObject *, PyTypeObject *);
API long long PyLong_AsLongLongAndOverflow(PyObject *, int *);
API unsigned long long PyLong_AsUnsignedLongLong(PyObject *);
API PyObject *PyErr_Occurred(void);
API void PyErr_Clear(void);
API void *PyMem_Malloc(size_t);
API void PyMem_Free(void *);
API double PyFloat_AsDouble(PyObject *);
API int PyDict_Next(PyObject *, Py_ssize_t *, PyObject **, PyObject **);
API Py_ssize_t PyList_Size(PyObject *);
API PyObject *PyList_GetItem(PyObject *, Py_ssize_t);
API Py_ssize_t PyTuple_Size(PyObject *);
API PyObject *PyTuple_GetItem(PyObject *, Py_ssize_t);
static int has_type(PyObject *p, PyTypeObject *t) { return p->ob_type == t || PyType_IsSubtype(p->ob_type, t); }
static int finite_double(double value) {
    union { double d; unsigned long long u; } bits; bits.d = value;
    return ((bits.u >> 52) & 2047) != 2047;
}
#define Py_None (&_Py_NoneStruct)
#define PyBool_Check(p) ((p)->ob_type == &PyBool_Type)
#define PyUnicode_Check(p) has_type(p, &PyUnicode_Type)
#define PyLong_CheckExact(p) ((p)->ob_type == &PyLong_Type)
#define PyFloat_CheckExact(p) ((p)->ob_type == &PyFloat_Type)
#define PyFloat_AS_DOUBLE(p) PyFloat_AsDouble(p)
#define Py_IS_FINITE(v) finite_double(v)
#define PyDict_Check(p) has_type(p, &PyDict_Type)
#define PyList_Check(p) has_type(p, &PyList_Type)
#define PyList_GET_SIZE(p) PyList_Size(p)
#define PyList_GET_ITEM(p, i) PyList_GetItem(p, i)
#define PyTuple_CheckExact(p) ((p)->ob_type == &PyTuple_Type)
#define PyTuple_GET_SIZE(p) PyTuple_Size(p)
#define PyTuple_GET_ITEM(p, i) PyTuple_GetItem(p, i)
int _fltused = 0;
#else
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#endif

#define CACHE_SLOTS 32768
typedef struct { PyObject *completed[CACHE_SLOTS]; } Guard;
static unsigned cache_slot(PyObject *value) {
    unsigned long long address = (unsigned long long)value;
    return (unsigned)(((address >> 4) ^ (address >> 13)) & (CACHE_SLOTS - 1));
}

static int supported(PyObject *value, unsigned depth, Guard *guard) {
    if (depth > 128) return 0; /* fallback also handles cycles/deeper inputs */
    if (value == Py_None || PyBool_Check(value) || PyUnicode_Check(value)) return 1;
    if (PyLong_CheckExact(value)) {
        int overflow = 0;
        (void)PyLong_AsLongLongAndOverflow(value, &overflow);
        if (PyErr_Occurred()) { PyErr_Clear(); return 0; }
        if (!overflow) return 1;
        if (overflow < 0) return 0;
        (void)PyLong_AsUnsignedLongLong(value);
        if (PyErr_Occurred()) { PyErr_Clear(); return 0; }
        return 1;
    }
    if (PyFloat_CheckExact(value)) return Py_IS_FINITE(PyFloat_AS_DOUBLE(value));
    if (PyDict_Check(value)) {
        unsigned slot = cache_slot(value);
        if (guard->completed[slot] == value) return 1;
        PyObject *key, *item; Py_ssize_t at = 0;
        while (PyDict_Next(value, &at, &key, &item)) {
            if (!PyUnicode_Check(key) || !supported(item, depth + 1, guard)) return 0;
        }
        guard->completed[slot] = value;
        return 1;
    }
    if (PyList_Check(value)) {
        unsigned slot = cache_slot(value);
        if (guard->completed[slot] == value) return 1;
        for (Py_ssize_t i = 0; i < PyList_GET_SIZE(value); ++i)
            if (!supported(PyList_GET_ITEM(value, i), depth + 1, guard)) return 0;
        guard->completed[slot] = value;
        return 1;
    }
    if (PyTuple_CheckExact(value)) {
        unsigned slot = cache_slot(value);
        if (guard->completed[slot] == value) return 1;
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(value); ++i)
            if (!supported(PyTuple_GET_ITEM(value, i), depth + 1, guard)) return 0;
        guard->completed[slot] = value;
        return 1;
    }
    return 0;
}

static int check_supported(PyObject *value) {
    Guard *guard = (Guard *)PyMem_Malloc(sizeof(Guard));
    if (!guard) return 0;
    /* Volatile stores avoid introducing a CRT memset dependency on Windows. */
    PyObject *volatile *entries = guard->completed;
    for (unsigned i = 0; i < CACHE_SLOTS; ++i) entries[i] = 0;
    int result = supported(value, 0, guard);
    PyMem_Free(guard);
    return result;
}

#ifdef HONOR_GIL313_STANDALONE
__declspec(dllexport) int honor_json_supported(PyObject *value) { return check_supported(value); }
#else
static PyObject *is_supported(PyObject *self, PyObject *value) {
    (void)self;
    return PyBool_FromLong(check_supported(value));
}

static PyMethodDef methods[] = {
    {"is_supported", (PyCFunction)is_supported, METH_O,
     "Check JSON types, finite binary64 floats and lossless native integer range."},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_json_guard", NULL, -1, methods
};
PyMODINIT_FUNC PyInit__json_guard(void) { return PyModule_Create(&module); }
#endif
