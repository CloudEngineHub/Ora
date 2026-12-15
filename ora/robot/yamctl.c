/* yamctl: the YAM control path in C. IK: compiled mirror of VirtualLeaderEefController._track (ora.robot.controllers) for the YAM arms.

Same algorithm and arithmetic as the mink 1.3 path it replaces: action decoding, mink FrameTask (lie ops copied
from mink/lie/_lie_ops_c.c), PostureTask continuity/acceleration, ConfigurationLimit, solve_ik damping, and the
daqp binary qpsolvers calls (daqp_quadprog with the daqp.solve defaults; its unconstrained exit is replicated
inline). FK replays mj_kinematics on the site chain (or calls MuJoCo, see yamctl.py). Only summation order vs
numpy/OpenBLAS (and mj_jac's com-based Jacobian) differs: ulp-level. Calls are GIL-free (ctypes), reentrant per
context. Nonzero return -> caller falls back to the Python path, which raises the original exception. */
#include <math.h>
#include <string.h>

typedef struct { int n, m, ms; const double *H, *f, *A, *bupper, *blower; int *sense; const int *break_points;
                 int nh, problem_type; } DAQPProblem;
typedef struct { double primal_tol, dual_tol, zero_tol, pivot_tol, progress_tol; int cycle_tol, iter_limit;
                 double fval_bound, eps_prox, eta_prox, rho_soft, rel_subopt, abs_subopt, sing_tol, refactor_tol,
                 time_limit, w_soft; int eq_reduction, presolve; } DAQPSettings;
typedef struct { double *x, *lam, fval, soft_slack; int exitflag, iter, nodes; double solve_time, setup_time; } DAQPResult;

typedef void (*kin_fn)(const void *, void *);
typedef void (*jac_fn)(const void *, const void *, double *, double *, int);
typedef void (*m2q_fn)(double *, const double *);
typedef void (*qp_fn)(DAQPResult *, DAQPProblem *, DAQPSettings *);

#define MAXV 16
enum { OK = 0, E_INPUT = 1, E_ROT6D = 2, E_GRIPPER = 3, E_LIMITS = 4, E_QP = 5, E_NONFINITE = 6 };

#define MAXB 16
typedef struct {
    const void *m; void *d; double *qpos; const double *sxpos, *sxmat; int site;
    double base_q[MAXV]; int qidx[6]; double lo[6], hi[6];
    /* analytic chain world -> site body (mj_kinematics order); use_mj = 1 calls MuJoCo instead */
    int use_mj, nb, nj, ssame;
    int bworld[MAXB], bj0[MAXB], bjn[MAXB], jtype[MAXV], jqadr[MAXV], jdof[MAXV];
    double bpos[MAXB][3], bquat[MAXB][4], jaxis[MAXV][3], jpos[MAXV][3], jq0[MAXV], spos[3], squat[4];
    double xaxis[MAXV][3], xanchor[MAXV][3], site_xpos[3], site_xmat[9];
} Arm;

typedef struct {
    int nv;
    Arm arm[2];
    int nlim; int lim_idx[MAXV]; double lim_lo[MAXV], lim_hi[MAXV], lim_gain; /* ConfigurationLimit */
    int nchk; int chk_adr[MAXV]; double chk_lo[MAXV], chk_hi[MAXV];          /* Configuration.check_limits */
    double fcost[6], fgain, flm;                                              /* FrameTask */
    double ccost[MAXV], cgain, clm, acost[MAXV], again, alm; int use_acc;     /* PostureTasks */
    double damping; int max_eval, qp_shortcut; double origin[2][3];
    kin_fn kin, compos; jac_fn jac; m2q_fn m2q; qp_fn qp;
} Ctx;

int fik_ctx_size(void) { return (int)sizeof(Ctx); }

/* ---- mink/lie/_lie_ops_c.c (verbatim math) ---- */
static const double EPS = 1e-10;
static inline double vec3_dot(const double *a, const double *b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }
static inline double vec3_norm(const double *v) { return sqrt(vec3_dot(v, v)); }
static inline double vec3_normalize(double *v) {
    double n = vec3_norm(v);
    if (n > 0.0) { double inv = 1.0 / n; v[0] *= inv; v[1] *= inv; v[2] *= inv; }
    return n;
}
static inline void quat_neg(double *o, const double *q) { o[0] = q[0]; o[1] = -q[1]; o[2] = -q[2]; o[3] = -q[3]; }
static inline void quat_mul(double *o, const double *a, const double *b) {
    o[0] = a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3];
    o[1] = a[0]*b[1] + a[1]*b[0] + a[2]*b[3] - a[3]*b[2];
    o[2] = a[0]*b[2] - a[1]*b[3] + a[2]*b[0] + a[3]*b[1];
    o[3] = a[0]*b[3] + a[1]*b[2] - a[2]*b[1] + a[3]*b[0];
}
static inline void quat_rotate(double *o, const double *v, const double *q) {
    double w = q[0], x = q[1], y = q[2], z = q[3];
    double tx = 2.0 * (y*v[2] - z*v[1]), ty = 2.0 * (z*v[0] - x*v[2]), tz = 2.0 * (x*v[1] - y*v[0]);
    o[0] = v[0] + w*tx + (y*tz - z*ty);
    o[1] = v[1] + w*ty + (z*tx - x*tz);
    o[2] = v[2] + w*tz + (x*ty - y*tx);
}
static inline void skew3(double *o, const double *v) {
    o[0] = 0.0; o[1] = -v[2]; o[2] = v[1]; o[3] = v[2]; o[4] = 0.0; o[5] = -v[0]; o[6] = -v[1]; o[7] = v[0]; o[8] = 0.0;
}
static inline void mat33_mul(double *C, const double *A, const double *B) {
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++)
        C[3*i+j] = A[3*i+0]*B[0*3+j] + A[3*i+1]*B[1*3+j] + A[3*i+2]*B[2*3+j];
}
static inline void mat33_transpose(double *o, const double *in) {
    o[0] = in[0]; o[1] = in[3]; o[2] = in[6]; o[3] = in[1]; o[4] = in[4]; o[5] = in[7]; o[6] = in[2]; o[7] = in[5]; o[8] = in[8];
}
static void so3_log(double *omega, const double *wxyz) {
    double q[4] = {wxyz[0], wxyz[1], wxyz[2], wxyz[3]};
    if (q[0] < 0.0) { q[0] = -q[0]; q[1] = -q[1]; q[2] = -q[2]; q[3] = -q[3]; }
    double v[3] = {q[1], q[2], q[3]};
    double norm = vec3_normalize(v);
    if (norm < EPS) { omega[0] = 0.0; omega[1] = 0.0; omega[2] = 0.0; return; }
    double angle = 2.0 * atan2(norm, q[0]);
    omega[0] = angle * v[0]; omega[1] = angle * v[1]; omega[2] = angle * v[2];
}
static void so3_ljacinv(double *out, const double *omega) {
    double theta = vec3_norm(omega), t2 = theta * theta, beta;
    if (theta < EPS) beta = (1.0/12.0) * (1.0 + t2/60.0 * (1.0 + t2/42.0 * (1.0 + t2/40.0)));
    else beta = (1.0/t2) * (1.0 - (theta * sin(theta) / (2.0 * (1.0 - cos(theta)))));
    double inner = vec3_dot(omega, omega);
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) out[3*i+j] = beta * (omega[i]*omega[j] - (i == j ? inner : 0.0));
    double a[3] = {-0.5*omega[0], -0.5*omega[1], -0.5*omega[2]};
    out[0*3+1] += -a[2]; out[0*3+2] += a[1]; out[1*3+0] += a[2]; out[1*3+2] += -a[0]; out[2*3+0] += -a[1]; out[2*3+1] += a[0];
    out[0] += 1.0; out[4] += 1.0; out[8] += 1.0;
}
static void mat33_to_quat(double *wxyz, const double *R) {
    double tr = R[0] + R[4] + R[8];
    if (tr > 0.0) {
        double s = sqrt(tr + 1.0) * 2.0;
        wxyz[0] = 0.25 * s; wxyz[1] = (R[7] - R[5]) / s; wxyz[2] = (R[2] - R[6]) / s; wxyz[3] = (R[3] - R[1]) / s;
    } else if (R[0] > R[4] && R[0] > R[8]) {
        double s = sqrt(1.0 + R[0] - R[4] - R[8]) * 2.0;
        wxyz[0] = (R[7] - R[5]) / s; wxyz[1] = 0.25 * s; wxyz[2] = (R[1] + R[3]) / s; wxyz[3] = (R[2] + R[6]) / s;
    } else if (R[4] > R[8]) {
        double s = sqrt(1.0 + R[4] - R[0] - R[8]) * 2.0;
        wxyz[0] = (R[2] - R[6]) / s; wxyz[1] = (R[1] + R[3]) / s; wxyz[2] = 0.25 * s; wxyz[3] = (R[5] + R[7]) / s;
    } else {
        double s = sqrt(1.0 + R[8] - R[0] - R[4]) * 2.0;
        wxyz[0] = (R[3] - R[1]) / s; wxyz[1] = (R[2] + R[6]) / s; wxyz[2] = (R[5] + R[7]) / s; wxyz[3] = 0.25 * s;
    }
    double n = sqrt(wxyz[0]*wxyz[0] + wxyz[1]*wxyz[1] + wxyz[2]*wxyz[2] + wxyz[3]*wxyz[3]);
    if (n > 0.0) { double inv = 1.0 / n; wxyz[0] *= inv; wxyz[1] *= inv; wxyz[2] *= inv; wxyz[3] *= inv; }
}
static void se3_log(double *tangent, const double *wxyz_xyz) {
    double omega[3]; so3_log(omega, wxyz_xyz);
    double theta = vec3_norm(omega), t2 = theta * theta, skw[9], skw2[9], vinv[9];
    skew3(skw, omega); mat33_mul(skw2, skw, skw);
    if (t2 < EPS) {
        for (int i = 0; i < 9; i++) vinv[i] = -0.5 * skw[i] + skw2[i] / 12.0;
    } else {
        double half = 0.5 * theta, coeff = (1.0 - 0.5 * theta * cos(half) / sin(half)) / t2;
        for (int i = 0; i < 9; i++) vinv[i] = -0.5 * skw[i] + coeff * skw2[i];
    }
    vinv[0] += 1.0; vinv[4] += 1.0; vinv[8] += 1.0;
    const double *t = wxyz_xyz + 4;
    tangent[0] = vinv[0]*t[0] + vinv[1]*t[1] + vinv[2]*t[2];
    tangent[1] = vinv[3]*t[0] + vinv[4]*t[1] + vinv[5]*t[2];
    tangent[2] = vinv[6]*t[0] + vinv[7]*t[1] + vinv[8]*t[2];
    tangent[3] = omega[0]; tangent[4] = omega[1]; tangent[5] = omega[2];
}
static void se3_inverse_multiply(double *out, const double *a, const double *b) {
    double inv_q[4], neg_t[3] = {-a[4], -a[5], -a[6]}, inv_t[3], rot[3];
    quat_neg(inv_q, a); quat_rotate(inv_t, neg_t, inv_q); quat_mul(out, inv_q, b); quat_rotate(rot, b + 4, inv_q);
    out[4] = rot[0] + inv_t[0]; out[5] = rot[1] + inv_t[1]; out[6] = rot[2] + inv_t[2];
}
static void se3_rminus(double *tangent, const double *a, const double *b) {
    double tmp[7]; se3_inverse_multiply(tmp, b, a); se3_log(tangent, tmp);
}
static void getQ(double *Q, const double *c) {
    const double *v = c, *w = c + 3;
    double theta = vec3_norm(w), t2 = theta * theta, A = 0.5, B, C, D;
    if (t2 < EPS) { B = (1.0/6.0) + (1.0/120.0) * t2; C = -(1.0/24.0) + (1.0/720.0) * t2; D = -(1.0/60.0); }
    else {
        double t4 = t2 * t2, st = sin(theta), ct = cos(theta);
        B = (theta - st) / (t2 * theta); C = (1.0 - 0.5*t2 - ct) / t4; D = (2.0*theta - 3.0*st + theta*ct) / (2.0 * t4 * theta);
    }
    double V[9], W[9], VW[9], WV[9], WVW[9], VWW[9], VWW_T[9], WVWW[9], WWVW[9];
    skew3(V, v); skew3(W, w); mat33_mul(VW, V, W); mat33_transpose(WV, VW); mat33_mul(WVW, WV, W); mat33_mul(VWW, VW, W);
    mat33_transpose(VWW_T, VWW); mat33_mul(WVWW, WVW, W); mat33_mul(WWVW, W, WVW);
    for (int i = 0; i < 9; i++)
        Q[i] = A * V[i] + B * (WV[i] + VW[i] + WVW[i]) - C * (VWW[i] - VWW_T[i] - 3.0*WVW[i]) + D * (WVWW[i] + WWVW[i]);
}
static void se3_jlog(double *jlog, const double *wxyz_xyz) {
    double tangent[6]; se3_log(tangent, wxyz_xyz);
    double neg[6] = {-tangent[0], -tangent[1], -tangent[2], -tangent[3], -tangent[4], -tangent[5]};
    for (int i = 0; i < 36; i++) jlog[i] = 0.0;
    if (vec3_dot(neg + 3, neg + 3) < EPS) { for (int i = 0; i < 6; i++) jlog[7*i] = 1.0; return; }
    double Qm[9], lji[9], QJ[9], JQJ[9];
    getQ(Qm, neg); so3_ljacinv(lji, neg + 3);
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) { jlog[6*i+j] = lji[3*i+j]; jlog[6*(i+3)+(j+3)] = lji[3*i+j]; }
    mat33_mul(QJ, Qm, lji); mat33_mul(JQJ, lji, QJ);
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) jlog[6*i+(j+3)] = -JQJ[3*i+j];
}

/* ---- numpy-equivalent helpers ---- */
static inline double sq_norm(const double *x, int n) { double s = 0.0; for (int i = 0; i < n; i++) s += x[i]*x[i]; return s; }
static inline int all_finite(const double *x, int n) { for (int i = 0; i < n; i++) if (!isfinite(x[i])) return 0; return 1; }
static inline double clip(double x, double lo, double hi) { x = x > lo ? x : lo; return x < hi ? x : hi; }
static inline void cross(double *o, const double *a, const double *b) {
    o[0] = a[1]*b[2] - a[2]*b[1]; o[1] = a[2]*b[0] - a[0]*b[2]; o[2] = a[0]*b[1] - a[1]*b[0];
}

/* EefPoseController._rot6d_to_matrix -> row-major 3x3 (columns col0, col1, col2). */
static int rot6d(double *R, const double *v) {
    const double feps = 2.220446049250313e-16;
    double fn = sqrt(vec3_dot(v, v));
    if (!isfinite(fn) || fn <= feps) return E_ROT6D;
    double sn = sqrt(vec3_dot(v + 3, v + 3));
    if (!isfinite(sn) || sn <= feps) return E_ROT6D;
    double c0[3] = {v[0] / fn, v[1] / fn, v[2] / fn}, s[3] = {v[3] / sn, v[4] / sn, v[5] / sn}, nrm[3], c1[3], c2[3];
    cross(nrm, c0, s);
    double nn = sqrt(vec3_dot(nrm, nrm));
    if (nn <= 8 * feps) return E_ROT6D;
    for (int i = 0; i < 3; i++) c2[i] = nrm[i] / nn;
    cross(c1, c2, c0);
    double n1 = sqrt(vec3_dot(c1, c1));
    for (int i = 0; i < 3; i++) c1[i] /= n1;
    cross(c2, c0, c1);
    for (int i = 0; i < 3; i++) { R[3*i] = c0[i]; R[3*i+1] = c1[i]; R[3*i+2] = c2[i]; }
    return OK;
}

/* EefPoseController.stationary_arm_mask for a finite (5, 20) chunk. */
static int stationary_mask(const double *chunk, double pos_thr, double rot_thr, int *out) {
    int st[2];
    for (int arm = 0; arm < 2; arm++) {
        int off = arm * 10; double R[5][9], ps = -INFINITY, rs = -INFINITY;
        for (int r = 0; r < 5; r++) if (rot6d(R[r], chunk + 20*r + off + 3)) return E_ROT6D;
        for (int i = 0; i < 5; i++) for (int j = i + 1; j < 5; j++) {
            const double *a = chunk + 20*i + off, *b = chunk + 20*j + off;
            double d[3] = {a[0] - b[0], a[1] - b[1], a[2] - b[2]}, p = sqrt(d[0]*d[0] + d[1]*d[1] + d[2]*d[2]), rel[9];
            if (p > ps || isnan(p)) ps = p;
            for (int u = 0; u < 3; u++) for (int w = 0; w < 3; w++)
                rel[3*u+w] = R[i][3*u]*R[j][3*w] + R[i][3*u+1]*R[j][3*w+1] + R[i][3*u+2]*R[j][3*w+2];
            double k[3] = {rel[7] - rel[5], rel[2] - rel[6], rel[3] - rel[1]};
            double ang = atan2(0.5 * sqrt(k[0]*k[0] + k[1]*k[1] + k[2]*k[2]), 0.5 * ((rel[0] + rel[4] + rel[8]) - 1.0));
            if (ang > rs || isnan(ang)) rs = ang;
        }
        st[arm] = ps <= pos_thr && rs <= rot_thr;
    }
    out[0] = out[1] = (st[0] + st[1] == 1);
    out[0] &= st[0]; out[1] &= st[1];
    return OK;
}

/* ---- solver ---- */
/* mju_* helpers as in MuJoCo's engine_util_spatial.c */
static inline void mj_rotvecquat(double *r, const double *v, const double *q) {
    if (q[0] == 1 && q[1] == 0 && q[2] == 0 && q[3] == 0) { r[0] = v[0]; r[1] = v[1]; r[2] = v[2]; return; }
    double t[3] = {q[0]*v[0] + q[2]*v[2] - q[3]*v[1], q[0]*v[1] + q[3]*v[0] - q[1]*v[2], q[0]*v[2] + q[1]*v[1] - q[2]*v[0]};
    r[0] = v[0] + 2 * (q[2]*t[2] - q[3]*t[1]);
    r[1] = v[1] + 2 * (q[3]*t[0] - q[1]*t[2]);
    r[2] = v[2] + 2 * (q[1]*t[1] - q[2]*t[0]);
}
static inline void mj_mulquat(double *r, const double *a, const double *b) {
    double t[4]; quat_mul(t, a, b); r[0] = t[0]; r[1] = t[1]; r[2] = t[2]; r[3] = t[3];
}
static inline void mj_quat2mat(double *r, const double *q) {
    if (q[0] == 1 && q[1] == 0 && q[2] == 0 && q[3] == 0) { for (int i = 0; i < 9; i++) r[i] = (i % 4 == 0); return; }
    const double q00 = q[0]*q[0], q01 = q[0]*q[1], q02 = q[0]*q[2], q03 = q[0]*q[3], q11 = q[1]*q[1], q12 = q[1]*q[2],
                 q13 = q[1]*q[3], q22 = q[2]*q[2], q23 = q[2]*q[3], q33 = q[3]*q[3];
    r[0] = q00 + q11 - q22 - q33; r[4] = q00 - q11 + q22 - q33; r[8] = q00 - q11 - q22 + q33;
    r[1] = 2*(q12 - q03); r[2] = 2*(q13 + q02); r[3] = 2*(q12 + q03);
    r[5] = 2*(q23 - q01); r[6] = 2*(q13 - q02); r[7] = 2*(q23 + q01);
}
static inline void mj_mulmatvec3(double *r, const double *m, const double *v) {
    r[0] = m[0]*v[0] + m[1]*v[1] + m[2]*v[2]; r[1] = m[3]*v[0] + m[4]*v[1] + m[5]*v[2]; r[2] = m[6]*v[0] + m[7]*v[1] + m[8]*v[2];
}

/* mj_kinematics restricted to the site's body chain, plus the site pose (mj_local2Global). */
static void fk_chain(Arm *a, const double *qpos) {
    double px[3] = {0, 0, 0}, pq[4] = {1, 0, 0, 0}, pm[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    for (int b = 0; b < a->nb; b++) {
        double xp[3], xq[4];
        if (a->bworld[b]) { memcpy(xp, a->bpos[b], sizeof xp); memcpy(xq, a->bquat[b], sizeof xq); }
        else { mj_mulmatvec3(xp, pm, a->bpos[b]); for (int i = 0; i < 3; i++) xp[i] += px[i]; mj_mulquat(xq, pq, a->bquat[b]); }
        for (int j = a->bj0[b]; j < a->bj0[b] + a->bjn[b]; j++) {
            mj_rotvecquat(a->xaxis[j], a->jaxis[j], xq);
            mj_rotvecquat(a->xanchor[j], a->jpos[j], xq);
            for (int i = 0; i < 3; i++) a->xanchor[j][i] += xp[i];
            double ang = qpos[a->jqadr[j]] - a->jq0[j];
            if (a->jtype[j] == 2) { for (int i = 0; i < 3; i++) xp[i] += a->xaxis[j][i] * ang; }
            else {
                double ql[4], vec[3];
                if (ang == 0) { ql[0] = 1; ql[1] = ql[2] = ql[3] = 0; }
                else { double sn = sin(ang*0.5); ql[0] = cos(ang*0.5); ql[1] = a->jaxis[j][0]*sn; ql[2] = a->jaxis[j][1]*sn; ql[3] = a->jaxis[j][2]*sn; }
                mj_mulquat(xq, xq, ql);
                mj_rotvecquat(vec, a->jpos[j], xq);
                for (int i = 0; i < 3; i++) xp[i] = a->xanchor[j][i] - vec[i];
            }
        }
        double nrm = sqrt(xq[0]*xq[0] + xq[1]*xq[1] + xq[2]*xq[2] + xq[3]*xq[3]);
        if (nrm < 1e-15) { xq[0] = 1; xq[1] = xq[2] = xq[3] = 0; }
        else if (fabs(nrm - 1) > 1e-15) { double inv = 1/nrm; for (int i = 0; i < 4; i++) xq[i] *= inv; }
        memcpy(px, xp, sizeof px); memcpy(pq, xq, sizeof pq); mj_quat2mat(pm, xq);
    }
    if (a->ssame == 1) { memcpy(a->site_xpos, px, sizeof px); memcpy(a->site_xmat, pm, sizeof pm); return; }
    mj_mulmatvec3(a->site_xpos, pm, a->spos); for (int i = 0; i < 3; i++) a->site_xpos[i] += px[i];
    if (a->ssame == 3) memcpy(a->site_xmat, pm, sizeof pm);
    else { double t[4]; mj_mulquat(t, pq, a->squat); mj_quat2mat(a->site_xmat, t); }
}

static void fk(const Ctx *c, Arm *a, const double *q) {
    if (a->use_mj) { memcpy(a->qpos, q, sizeof(double) * c->nv); c->kin(a->m, a->d); c->compos(a->m, a->d); }
    else fk_chain(a, q);
}

/* World-aligned site Jacobian (mj_jacSite layout: jacp 3 x nv then jacr 3 x nv). */
static void site_jac(const Ctx *c, const Arm *a, double *jac) {
    int nv = c->nv;
    if (a->use_mj) { c->jac(a->m, a->d, jac, jac + 3 * nv, a->site); return; }
    memset(jac, 0, sizeof(double) * 6 * nv);
    for (int j = 0; j < a->nj; j++) {
        int d = a->jdof[j]; const double *ax = a->xaxis[j];
        if (a->jtype[j] == 2) { for (int i = 0; i < 3; i++) jac[i*nv + d] = ax[i]; continue; }
        double off[3] = {a->site_xpos[0] - a->xanchor[j][0], a->site_xpos[1] - a->xanchor[j][1], a->site_xpos[2] - a->xanchor[j][2]}, cp[3];
        cross(cp, ax, off);
        for (int i = 0; i < 3; i++) { jac[i*nv + d] = cp[i]; jac[(3 + i)*nv + d] = ax[i]; }
    }
}

/* Verification hook: FK + Jacobian at q through the active path. out: site pos[3], mat[9], jac[6 nv]. */
int fik_fk(const Ctx *c, int arm, const double *q, double *out) {
    Arm *a = (Arm *)&c->arm[arm];
    fk(c, a, q);
    memcpy(out, a->sxpos, 3 * sizeof(double)); memcpy(out + 3, a->sxmat, 9 * sizeof(double));
    site_jac(c, a, out + 12);
    return OK;
}
static void frame_pose(const Arm *a, double *T) { mat33_to_quat(T, a->sxmat); T[4] = a->sxpos[0]; T[5] = a->sxpos[1]; T[6] = a->sxpos[2]; }

static int check_limits(const Ctx *c, const double *q) {
    for (int i = 0; i < c->nchk; i++) {
        double v = q[c->chk_adr[i]];
        if (v < c->chk_lo[i] - 1e-6 || v > c->chk_hi[i] + 1e-6) return E_LIMITS;
    }
    return OK;
}

/* VirtualLeaderEefController._objective at the current FK state. */
/* T, e: frame pose and FrameTask error at this state, reused by the next solve_qp (mink recomputes them). */
static int objective(const Ctx *c, const Arm *a, const double *goal, const double *q, const double *ct, const double *at,
                     double *cost, double *T, double *e) {
    double r[MAXV]; int nv = c->nv;
    frame_pose(a, T); se3_rminus(e, goal, T);
    for (int i = 0; i < 6; i++) r[i] = c->fcost[i] * e[i];
    if (!all_finite(r, 6)) return E_NONFINITE;
    double s = sq_norm(r, 6);
    for (int i = 0; i < nv; i++) r[i] = c->ccost[i] * (q[i] - ct[i]);
    if (!all_finite(r, nv)) return E_NONFINITE;
    s = s + sq_norm(r, nv);
    if (c->use_acc) {
        for (int i = 0; i < nv; i++) r[i] = c->acost[i] * (q[i] - at[i]);
        if (!all_finite(r, nv)) return E_NONFINITE;
        s = s + sq_norm(r, nv);
    }
    *cost = s;
    return OK;
}

/* DAQP 0.12.0 (MIT, D. Arnstrom; csrc/src/utils.c): the exact arithmetic of daqp_quadprog when it returns the
   unconstrained optimum: daqp_update_R (dense, no regularization, deferred inverse), daqp_check_unconstrained
   (daqp_cholesky_solve + primal feasibility). Returns 0 whenever DAQP would take any other path. */
static int daqp_unconstrained(int n, const double *H, const double *f, int m, const double *A, const double *bu,
                              const double *bl, double *x) {
    const double zero_tol = 1e-11, primal_tol = 1e-6;
    int i, j, k, disp, disp2, is_diagonal = 1;
    for (i = 0; i < n && is_diagonal; i++) {
        const double *Hi = H + i*n + i;
        for (j = 1; j < n - i; j++) if (Hi[j] > zero_tol || Hi[j] < -zero_tol) { is_diagonal = 0; break; }
    }
    if (is_diagonal) return 0;
    double R[MAXV * (MAXV + 1) / 2], v[MAXV], min_pivot = 1e30, max_pivot = 0;
    for (i = 0, disp = 0; i < n; i++) {
        R[disp++] = H[i*n + i] + 0;
        for (j = i + 1; j < n; j++) R[disp++] = (double)0.5 * (H[i*n + j] + H[j*n + i]);
    }
    for (i = 0, disp = 0; i < n; disp += n - i, i++) {
        double pivot = R[disp];
        for (k = 0, disp2 = i; k < i; k++, disp2 += n - k) pivot -= R[disp2] * R[disp2];
        if (pivot <= zero_tol) return 0;
        if (pivot < min_pivot) min_pivot = pivot;
        if (pivot > max_pivot) max_pivot = pivot;
        double inv_diag = 1 / sqrt(pivot);
        for (j = 1; i >= 2 && j + 4 <= n - i; j += 4) {
            double s0 = R[disp + j], s1 = R[disp + j + 1], s2 = R[disp + j + 2], s3 = R[disp + j + 3];
            for (k = 0, disp2 = i; k < i; k++, disp2 += n - k) {
                const double cc = R[disp2];
                s0 -= cc * R[disp2 + j]; s1 -= cc * R[disp2 + j + 1]; s2 -= cc * R[disp2 + j + 2]; s3 -= cc * R[disp2 + j + 3];
            }
            R[disp + j] = s0 * inv_diag; R[disp + j + 1] = s1 * inv_diag; R[disp + j + 2] = s2 * inv_diag; R[disp + j + 3] = s3 * inv_diag;
        }
        for (; j < n - i; j++) {
            for (k = 0, disp2 = i; k < i; k++, disp2 += n - k) R[disp + j] -= R[disp2] * R[disp2 + j];
            R[disp + j] *= inv_diag;
        }
        R[disp] = inv_diag;
    }
    if (min_pivot <= zero_tol * max_pivot) return 0;
    double dmin = 1e30, dmax = 0;
    for (i = 0, disp = 0; i < n; disp += n - i, i++) { double d = R[disp]; if (d < dmin) dmin = d; if (d > dmax) dmax = d; }
    const double cond = 100 * (dmax * dmax) / (dmin * dmin);
    if (!(isfinite(dmin) && isfinite(dmax) && dmin > 0 && isfinite(cond) && n * 2.220446049250313e-16 * cond <= 0.1)) return 0;
    int offset; double sum;
    for (i = 0; i < n; i++) v[i] = f[i];
    for (i = 0, disp = 0; i < n; i++) {
        const double vi = (v[i] *= R[disp++]);
        for (j = i + 1; j < n; j++) v[j] -= R[disp++] * vi;
    }
    for (i = n - 1, offset = n * (n + 1) / 2; i >= 0; i--) {
        sum = -v[i];
        offset -= n - i;
        for (j = i + 1; j < n; j++) sum -= R[offset + j - i] * x[j];
        x[i] = sum * R[offset];
    }
    for (i = 0; i < n; i++) if (!isfinite(x[i])) return 0;
    for (i = 0, disp = 0; i < m; i++) {
        for (j = 0, sum = 0.0; j < n; j++) sum += A[disp++] * x[j];
        if (bu[i] - sum < -primal_tol || bl[i] - sum > primal_tol) return 0;
    }
    return 1;
}

static __thread double *dbg_trace;
/* Debug hook (tests): per arm-solve, record (q[6], cost) for every iterate into buf (2 arms x 25 x 7). */
void fik_set_trace(double *buf) { dbg_trace = buf; }
/* mink.solve_ik(config, (frame, continuity[, acceleration]), dt=1, daqp, ConfigurationLimit) -> v. */
static int solve_qp(const Ctx *c, Arm *a, const double *goal, const double *q, const double *ct, const double *at,
                    const double *T, const double *e, int *shortcut, double *v) {
    int nv = c->nv, nl = c->nlim, m = 2 * nl;
    double Ttb[7], jl[36], jac[6 * MAXV], jb[6 * MAXV], J[6 * MAXV], R[9];
    double we[6], wc[MAXV], wa[MAXV], H[MAXV * MAXV], f[MAXV], G[2 * MAXV * MAXV], h[2 * MAXV], bl[2 * MAXV], lam[2 * MAXV];
    int sense[2 * MAXV];
    site_jac(c, a, jac);
    mat33_transpose(R, a->sxmat);                              /* A_fw = blockdiag(R^T, R^T) */
    for (int b = 0; b < 2; b++) for (int i = 0; i < 3; i++) for (int j = 0; j < nv; j++) {
        const double *col = jac + 3 * b * nv + j;
        jb[(3*b+i)*nv + j] = R[3*i]*col[0] + R[3*i+1]*col[nv] + R[3*i+2]*col[2*nv];
    }
    se3_inverse_multiply(Ttb, goal, T);
    se3_jlog(jl, Ttb);
    for (int i = 0; i < 6; i++) for (int j = 0; j < nv; j++) {
        double s = 0.0;
        for (int k = 0; k < 6; k++) s += (-jl[6*i+k]) * jb[k*nv + j];
        J[i*nv + j] = c->fcost[i] * s;                         /* weighted jacobian */
    }
    for (int i = 0; i < 6; i++) we[i] = c->fcost[i] * (-c->fgain * e[i]);
    for (int i = 0; i < nv; i++) wc[i] = c->ccost[i] * (-c->cgain * (q[i] - ct[i]));
    double mu = 0.0;
    mu += c->flm * sq_norm(we, 6);
    mu += c->clm * sq_norm(wc, nv);
    if (c->use_acc) { for (int i = 0; i < nv; i++) wa[i] = c->acost[i] * (-c->again * (q[i] - at[i])); mu += c->alm * sq_norm(wa, nv); }
    /* H = W^T W, f = -(w_e @ W) with W = [J_frame; diag(ccost); diag(acost)] */
    for (int i = 0; i < nv; i++) {
        for (int j = 0; j < nv; j++) {
            double s = 0.0;
            for (int k = 0; k < 6; k++) s += J[k*nv + i] * J[k*nv + j];
            if (i == j) { s += c->ccost[i] * c->ccost[i]; if (c->use_acc) s += c->acost[i] * c->acost[i]; }
            H[i*nv + j] = s;
        }
        double s = 0.0;
        for (int k = 0; k < 6; k++) s += we[k] * J[k*nv + i];
        s += wc[i] * c->ccost[i];
        if (c->use_acc) s += wa[i] * c->acost[i];
        f[i] = -s;
    }
    double diag = c->damping + mu;
    for (int i = 0; i < nv; i++) H[i*nv + i] += diag;
    /* ConfigurationLimit: [P; -P] dq <= [gain (upper - q); gain (q - lower)] */
    for (int r = 0; r < nl; r++) {
        int d = c->lim_idx[r];
        for (int j = 0; j < nv; j++) { G[r*nv + j] = 0.0; G[(nl + r)*nv + j] = -0.0; }
        G[r*nv + d] = 1.0; G[(nl + r)*nv + d] = -1.0;
        h[r] = c->lim_gain * (c->lim_hi[d] - q[d]);
        h[nl + r] = c->lim_gain * (q[d] - c->lim_lo[d]);
    }
    for (int r = 0; r < m; r++) { bl[r] = -1e30; sense[r] = 0; }
    /* Try DAQP's unconstrained exit inline unless the last try this arm failed (a limit is likely active);
       either way the result is DAQP's, the gate only skips wasted work. */
    if (c->qp_shortcut) {
        if (*shortcut < 0) (*shortcut)++;
        else if (daqp_unconstrained(nv, H, f, m, G, h, bl, v)) return OK;
        else *shortcut = -4;
    }
    DAQPProblem prob = {nv, m, 0, H, f, G, h, bl, sense, NULL, 0, 0};
    DAQPSettings set = {1e-6, 1e-12, 1e-11, 1e-8, 1e-14, 10, 10000, 1e30, -1e-6, -1.0, 1e-6, 0, 0, 3.7e-11, 1e-9, 0, 0, 0, 1};
    DAQPResult res = {v, lam, 0, 0, 0, 0, 0, 0, 0};
    c->qp(&res, &prob, &set);
    return res.exitflag > 0 ? OK : E_QP;
}

/* One arm of _track. q0/prev already clipped. Writes best arm joints + diagnostics[6]. */
static int track_arm(const Ctx *c, int arm, const double *goal, const double *q0, const double *prev, double *out, double *dg) {
    Arm *a = (Arm *)&c->arm[arm]; int nv = c->nv;
    double q[MAXV], ct[MAXV], at[MAXV], best[MAXV], v[MAXV], T[7], e[6], cost, best_cost;
    int st, evals = 0, conv = 0, shortcut = 0, best_it = 0;
    memcpy(q, a->base_q, sizeof(double) * nv);
    for (int i = 0; i < 6; i++) q[a->qidx[i]] = q0[i];
    memcpy(ct, q, sizeof(double) * nv); memcpy(at, q, sizeof(double) * nv);
    for (int i = 0; i < 6; i++) at[a->qidx[i]] = 2 * q0[i] - prev[i];
    fk(c, a, q);
    memcpy(best, q, sizeof(double) * nv);
    if ((st = objective(c, a, goal, q, ct, at, &best_cost, T, e))) return st;
    double *tr = dbg_trace ? dbg_trace + arm * 25 * 7 : NULL;
    if (tr) { for (int i = 0; i < 6; i++) tr[i] = q[a->qidx[i]]; tr[6] = best_cost; }
    for (evals = 1; evals <= c->max_eval; evals++) {
        if ((st = check_limits(c, q))) return st;
        if ((st = solve_qp(c, a, goal, q, ct, at, T, e, &shortcut, v))) return st;
        for (int i = 0; i < nv; i++) q[i] += 1.0 * v[i];
        if (!all_finite(q, nv)) return E_NONFINITE;
        if ((st = check_limits(c, q))) return st;
        for (int i = 0; i < 6; i++) { int k = a->qidx[i]; q[k] = clip(q[k], a->lo[i], a->hi[i]); }
        fk(c, a, q);
        if ((st = objective(c, a, goal, q, ct, at, &cost, T, e))) return st;
        if (tr && evals < 25) { for (int i = 0; i < 6; i++) tr[7 * evals + i] = q[a->qidx[i]]; tr[7 * evals + 6] = cost; }
        if (cost < best_cost) { memcpy(best, q, sizeof(double) * nv); best_cost = cost; best_it = evals; }
        double vn = 0.0;
        for (int i = 0; i < 6; i++) vn += v[a->qidx[i]] * v[a->qidx[i]];
        if (sqrt(vn) <= 1e-8) { conv = 1; break; }
    }
    if (evals > c->max_eval) evals = c->max_eval;
    fk(c, a, best);
    for (int i = 0; i < 6; i++) out[i] = best[a->qidx[i]];
    double dp[3];
    frame_pose(a, T); se3_rminus(e, goal, T);
    for (int i = 0; i < 3; i++) dp[i] = a->sxpos[i] - goal[4 + i];
    dg[0] = sqrt(sq_norm(e, 6)); dg[1] = sqrt(sq_norm(dp, 3)); dg[2] = sqrt(sq_norm(e + 3, 3)); dg[3] = evals; dg[4] = conv; dg[5] = best_it;
    return OK;
}

/* compute_joint_targets for one 20D Rot6D row: decode goals, then _track both arms. diag: 2 x 6. */
static int track_row(const Ctx *c, const double *act, const double *anchor, const double (*anchor_R)[9],
                     const double *seed, const double *prev, double *out, double *diag) {
    double g0 = act[9], g1 = act[19], goal[2][7];
    if (g0 < 0.0 || g1 < 0.0 || g0 > 1.0 || g1 > 1.0) return E_GRIPPER;
    for (int arm = 0; arm < 2; arm++) {
        int off = 10 * arm; double D[9], M[9];
        if (rot6d(D, act + off + 3)) return E_ROT6D;
        mat33_mul(M, D, anchor_R[arm]);
        c->m2q(goal[arm], M);
        for (int i = 0; i < 3; i++) goal[arm][4 + i] = anchor[off + i] + act[off + i] - c->origin[arm][i];
    }
    memcpy(out, seed, 14 * sizeof(double));
    for (int arm = 0; arm < 2; arm++) {
        const Arm *a = &c->arm[arm]; int s0 = 7 * arm, st; double q0[6], pv[6];
        for (int i = 0; i < 6; i++) {
            q0[i] = clip(seed[s0 + i], a->lo[i], a->hi[i]);
            pv[i] = prev ? clip(prev[s0 + i], a->lo[i], a->hi[i]) : q0[i];
        }
        if ((st = track_arm(c, arm, goal[arm], q0, pv, out + s0, diag + 6 * arm))) return st;
    }
    out[6] = g0; out[13] = g1;
    return OK;
}

static int anchor_rotations(const double *anchor, double (*R)[9]) {
    for (int arm = 0; arm < 2; arm++) if (rot6d(R[arm], anchor + 10 * arm + 3)) return E_ROT6D;
    return OK;
}

/* One compute_joint_targets(seed, action, anchor, previous_seed_state=prev) call (prev may be NULL). */
int fik_track(const Ctx *c, const double *act, const double *anchor, const double *seed, const double *prev,
              double *out, double *diag) {
    double R[2][9];
    if (!all_finite(act, 20) || !all_finite(anchor, 20) || !all_finite(seed, 14) || (prev && !all_finite(prev, 14))) return E_INPUT;
    if (anchor_rotations(anchor, R)) return E_ROT6D;
    return track_row(c, act, anchor, (const double (*)[9])R, seed, prev, out, diag);
}

/* YamKinematics.plan: n Rot6D rows (20D) against one anchor, seed/previous chained like serving.
   prev may be NULL. rows: n x 14. diag: n x 2 x 6 (pose/position/orientation error, evaluations, converged, best
   iterate). stationary: mask of the (5, 20) chunk (n == 5). */
int fik_plan(const Ctx *c, const double *chunk, int n, const double *anchor, const double *seed_in, const double *prev_in,
             double pos_thr, double rot_thr, int *stationary, double *rows, double *diag) {
    double R[2][9], seed[14], prev[14];
    if (n != 5 || !all_finite(chunk, 20 * n)) return E_INPUT;
    if (stationary_mask(chunk, pos_thr, rot_thr, stationary)) return E_ROT6D;
    if (!all_finite(anchor, 20) || !all_finite(seed_in, 14) || (prev_in && !all_finite(prev_in, 14))) return E_INPUT;
    if (anchor_rotations(anchor, R)) return E_ROT6D;
    memcpy(seed, seed_in, sizeof seed);
    if (prev_in) memcpy(prev, prev_in, sizeof prev);
    for (int r = 0, st; r < n; r++) {
        if ((st = track_row(c, chunk + 20 * r, anchor, (const double (*)[9])R, seed, r || prev_in ? prev : NULL,
                            rows + 14 * r, diag + 12 * r))) return st;
        memcpy(prev, seed, sizeof seed);
        memcpy(seed, rows + 14 * r, sizeof seed);
    }
    return OK;
}

/* ---------------------------------------------------------------------------------------------------------------
   Joint playback uses the operation order of the NumPy reference so targets are bitwise equal. The one
   transcendental, numpy's array cube in the stationary settle, goes through cube_fn: libm pow, or numpy's own SVML
   pow8 kernel where numpy dispatches to it (AVX-512 hosts; yamctl.py selects it). One reentrant struct per robot. */
#define NJ 14
#define MAXR 64
#define MAXEV 1024
enum { P_TIME = 10, P_IDENT, P_TARGETS, P_READY, P_BOUNDS, P_OVERFLOW, P_ARMS, P_RAMP, P_STOP, P_EVENTS };

typedef void (*cube_fn)(const double *x, double *out, int n);  /* out[i] = x[i] ** 3 as numpy computes it */
static void cube_libm(const double *x, double *out, int n) { for (int i = 0; i < n; i++) out[i] = pow(x[i], 3.0); }
#if defined(__x86_64__)
#include <immintrin.h>
typedef __m512d (*pow8_fn)(__m512d, __m512d);
static pow8_fn svml_pow8;
void yc_set_svml_pow8(void *fn) { svml_pow8 = (pow8_fn)fn; }
__attribute__((target("avx512f"))) static void cube_svml(const double *x, double *out, int n) {
    double a[8] = {1, 1, 1, 1, 1, 1, 1, 1}, r[8];
    memcpy(a, x, sizeof(double) * n);  /* n <= 8: one vector, lanes are independent */
    _mm512_storeu_pd(r, svml_pow8(_mm512_loadu_pd(a), _mm512_set1_pd(3.0)));
    memcpy(out, r, sizeof(double) * n);
}
int yc_cube(int svml, const double *x, double *out, int n) {  /* probe for yamctl.py's kernel selection */
    if (n > 8 || (svml && !svml_pow8)) return E_INPUT;
    (svml ? cube_svml : cube_libm)(x, out, n);
    return OK;
}
#else
void yc_set_svml_pow8(void *fn) { (void)fn; }
int yc_cube(int svml, const double *x, double *out, int n) { if (svml || n > 8) return E_INPUT; cube_libm(x, out, n); return OK; }
#endif
static int use_svml;
void yc_use_svml(int on) { use_svml = on; }
int yc_svml(void) { return use_svml; }
static void cube(const double *x, double *out, int n) {
#if defined(__x86_64__)
    if (use_svml) { cube_svml(x, out, n); return; }
#endif
    cube_libm(x, out, n);
}
static inline double clamp(double x, double lo, double hi) { x = x > lo ? x : lo; return x < hi ? x : hi; }  /* np.clip */

typedef struct { double start[NJ], target[NJ], speed, start_time, duration; } Ramp;
typedef struct { double start[6], velocity[6], bounds[6][2], target[6], jd[6], start_time, duration; } Stop;
typedef struct { double identity, ready; int n, arms[2]; double t[MAXR][NJ]; } Chunk;
typedef struct { double identity; int row, count; double time; } Event;
typedef struct {
    double period, speed, bounds[NJ][2], position[NJ];
    int nq, has_active, has_ramp, has_deadline, has_seg, has_rec, stop_on[2];
    Chunk queue[2], active;
    Ramp ramp;
    Stop stops[2];
    int row, extrapolating, connected, underflows, started_once, paused, nev;
    double deadline, seg_a[NJ], seg_b[NJ], seg_t, seg_end, last_identity, last_time, rec_a[NJ], rec_b[NJ], rec_t;
    Event ev[MAXEV];
} Pb;
int yc_pb_size(void) { return (int)sizeof(Pb); }

static const int ARM0[2] = {0, 7};
static inline int finite_(double x) { return isfinite(x); }

/* FixedTargetPlayback.__init__ */
int yc_ramp_init(Ramp *r, const double *start, const double *target, double control_dt, double speed, double start_time) {
    if (!all_finite(start, NJ) || !all_finite(target, NJ)) return P_TARGETS;
    if (!finite_(speed) || !(0.25 <= speed && speed <= 1.0)) return P_RAMP;
    if (!finite_(control_dt) || control_dt <= 0 || !finite_(start_time)) return P_TIME;
    memcpy(r->start, start, sizeof r->start); memcpy(r->target, target, sizeof r->target);
    r->speed = speed; r->start_time = start_time;
    double arm = -INFINITY, grip = -INFINITY;
    for (int i = 0; i < NJ; i++) {
        double d = fabs(r->target[i] - r->start[i]);
        if (i == 6 || i == 13) grip = d > grip ? d : grip; else arm = d > arm ? d : arm;
    }
    double a = control_dt / speed, b = 1.875 * arm / (6.0 * speed),
           c = sqrt((10.0 / sqrt(3.0)) * arm / (60.0 * pow(speed, 2.0))), d = 1.875 * grip / (2.0 * speed), m = a;
    if (b > m) m = b;
    if (c > m) m = c;
    if (d > m) m = d;
    r->duration = m;
    return OK;
}

/* FixedTargetPlayback.sample: 1 = finished */
int yc_ramp_sample(const Ramp *r, double now, double *out) {
    if (!finite_(now)) return -P_TIME;
    double p = (now - r->start_time) / r->duration;
    if (p >= 1.0) { memcpy(out, r->target, sizeof r->target); return 1; }
    if (p <= 0.0) { memcpy(out, r->start, sizeof r->start); return 0; }
    double blend = pow(p, 3.0) * (10.0 + p * (-15.0 + 6.0 * p));
    for (int i = 0; i < NJ; i++) out[i] = r->start[i] + blend * (r->target[i] - r->start[i]);
    return 0;
}

/* StationaryTargetPlayback.__init__ for one arm (6 joints) */
static int stop_init(Stop *s, const double *start, const double *velocity, double duration, double start_time,
                     const double (*bounds)[2]) {
    for (int i = 0; i < 6; i++) if (!finite_(start[i]) || !finite_(velocity[i])) return P_STOP;
    for (int i = 0; i < 6; i++) if (isnan(bounds[i][0]) || isnan(bounds[i][1]) || bounds[i][0] > bounds[i][1]) return P_STOP;
    for (int i = 0; i < 6; i++) if (start[i] < bounds[i][0] || start[i] > bounds[i][1]) return P_STOP;
    if (!finite_(duration) || duration <= 0 || !finite_(start_time)) return P_STOP;
    s->start_time = start_time;
    double mx = -INFINITY;
    for (int i = 0; i < 6; i++) {
        s->start[i] = s->target[i] = start[i]; s->velocity[i] = velocity[i];
        s->bounds[i][0] = bounds[i][0]; s->bounds[i][1] = bounds[i][1];
        s->jd[i] = duration;
        if (velocity[i] != 0) {
            double room = velocity[i] > 0 ? bounds[i][1] - start[i] : start[i] - bounds[i][0];
            double t = room / fabs(velocity[i]) * (81.0 / 16.0);
            s->jd[i] = duration < t ? duration : t;  /* np.minimum(duration, t): NaN propagates */
        }
        if (s->jd[i] == 0) s->velocity[i] = 0;
        mx = s->jd[i] > mx ? s->jd[i] : mx;
    }
    s->duration = mx;
    return OK;
}

/* StationaryTargetPlayback.state: q (clipped), v, a */
static void stop_state(const Stop *s, double now, double *q, double *v, double *a) {
    if (now >= s->start_time + s->duration) {
        for (int i = 0; i < 6; i++) { q[i] = s->target[i]; v[i] = 0; a[i] = 0; }
        return;
    }
    double u[6], rem[6], rem3[6];
    for (int i = 0; i < 6; i++) {
        u[i] = s->jd[i] > 0 ? (now - s->start_time) / s->jd[i] : 1.0;
        u[i] = clamp(u[i], 0, 1);
        rem[i] = 1 - u[i];
    }
    cube(rem, rem3, 6);
    for (int i = 0; i < 6; i++) {
        double qi = s->start[i] + s->velocity[i] * s->jd[i] * u[i] * rem3[i] * (1 + 3 * u[i]);
        v[i] = s->velocity[i] * (rem[i] * rem[i]) * (1 + 2 * u[i] - 15 * (u[i] * u[i]));
        a[i] = s->jd[i] > 0 ? -12 * s->velocity[i] * u[i] * rem[i] * (3 - 5 * u[i]) / s->jd[i] : 0.0;
        q[i] = clamp(qi, s->bounds[i][0], s->bounds[i][1]);
    }
}

/* LinearChunkPlayback.__init__ */
int yc_pb_init(Pb *p, double period, const double *bounds, const double *start, double now, int recovery, double speed) {
    memset(p, 0, sizeof *p);
    p->period = period; p->speed = speed;
    if (!finite_(speed) || !(0.25 <= speed && speed <= 1)) return P_RAMP;
    memcpy(p->bounds, bounds, sizeof p->bounds); memcpy(p->position, start, sizeof p->position);
    if (!finite_(period) || period <= 0) return P_TIME;
    for (int i = 0; i < NJ; i++) if (isnan(p->bounds[i][0]) || isnan(p->bounds[i][1]) || p->bounds[i][0] > p->bounds[i][1]) return P_BOUNDS;
    if (!all_finite(p->position, NJ) || !finite_(now)) return P_TARGETS;
    p->last_time = now; p->started_once = recovery;
    return OK;
}

void yc_pb_pause(Pb *p) { p->paused = 1; }

int yc_pb_resume(Pb *p, double now) {
    if (!p->paused) return OK;
    if (!finite_(now) || now < p->last_time) return P_TIME;
    double shift = now - p->last_time;
    if (p->has_deadline) p->deadline += shift;
    if (p->has_seg) { p->seg_t += shift; p->seg_end += shift; }
    if (p->has_rec) p->rec_t += shift;
    if (p->has_ramp) p->ramp.start_time += shift;
    for (int k = 0; k < 2; k++) if (p->stop_on[k]) p->stops[k].start_time += shift;
    for (int k = 0; k < p->nq; k++) p->queue[k].ready += shift;
    p->last_time = now; p->paused = 0;
    return OK;
}

int yc_pb_enqueue(Pb *p, double identity, const double *targets, int n, double ready_at, int left, int right) {
    if (!finite_(identity) || identity <= p->last_identity) return P_IDENT;
    if (n < 2 || n > MAXR || !all_finite(targets, n * NJ)) return P_TARGETS;
    if (!finite_(ready_at)) return P_READY;
    for (int r = 0; r < n; r++) for (int i = 0; i < NJ; i++) {
        double x = targets[r * NJ + i];
        if (x < p->bounds[i][0] - 1e-9 || x > p->bounds[i][1] + 1e-9) return P_BOUNDS;
    }
    if (p->nq >= (p->paused ? 2 : 1)) return P_OVERFLOW;
    if (left && right) return P_ARMS;
    Chunk *c = &p->queue[p->nq++];
    c->identity = identity; c->ready = ready_at; c->n = n; c->arms[0] = !!left; c->arms[1] = !!right;
    memcpy(c->t, targets, sizeof(double) * n * NJ);
    p->last_identity = identity;
    return OK;
}

static void reference_state(const Pb *p, double now, double *pos, double *vel) {
    memcpy(pos, p->position, sizeof p->position);
    for (int i = 0; i < NJ; i++) vel[i] = 0.0;
    if (p->has_seg) {
        double duration = p->seg_end - p->seg_t, f = clamp((now - p->seg_t) / duration, 0.0, 1.0);
        for (int i = 0; i < NJ; i++) {
            double raw = p->seg_a[i] + f * (p->seg_b[i] - p->seg_a[i]);
            pos[i] = clamp(raw, p->bounds[i][0], p->bounds[i][1]);
            if (now <= p->seg_end) vel[i] = (raw < p->bounds[i][0] || raw > p->bounds[i][1]) ? 0.0 : (p->seg_b[i] - p->seg_a[i]) / duration;
        }
    }
    for (int k = 0; k < 2; k++) if (p->stop_on[k]) {
        double a[6];
        stop_state(&p->stops[k], now, pos + ARM0[k], vel + ARM0[k], a);
    }
}

/* _arm_modes: pos = the reference position before the change; released[k] set for released arms */
static int arm_modes(Pb *p, const int *arms, double now, double *pos, int *released) {
    double vel[NJ];
    reference_state(p, now, pos, vel);
    for (int k = 0; k < 2; k++) {
        released[k] = 0;
        if (arms[k] && !p->stop_on[k]) {
            double b[6][2];
            for (int i = 0; i < 6; i++) { b[i][0] = p->bounds[ARM0[k] + i][0]; b[i][1] = p->bounds[ARM0[k] + i][1]; }
            int st = stop_init(&p->stops[k], pos + ARM0[k], vel + ARM0[k], 2 * p->period, now, (const double (*)[2])b);
            if (st) return st;
            p->stop_on[k] = 1;
        } else if (!arms[k] && p->stop_on[k]) { p->stop_on[k] = 0; released[k] = 1; }
    }
    return OK;
}

static int event(Pb *p, int row, double t) {
    if (p->nev >= MAXEV) return P_EVENTS;
    p->ev[p->nev++] = (Event){p->active.identity, row, p->active.n, t};
    return OK;
}

static int select_segment(Pb *p, double t0) {
    const Chunk *c = &p->active;
    const int *arms = c->arms;
    double start[NJ], end[NJ], pos[NJ];
    int released[2], st;
    memcpy(start, c->t[p->row], sizeof start);
    p->extrapolating = p->connected = 0;
    if (p->row + 1 < c->n) memcpy(end, c->t[p->row + 1], sizeof end);
    else if (p->nq && p->queue[0].ready <= t0) { memcpy(end, p->queue[0].t[0], sizeof end); arms = p->queue[0].arms; p->connected = 1; }
    else {  /* continue the preceding joint slope for one final interval */
        for (int i = 0; i < NJ; i++) end[i] = start[i] + (start[i] - c->t[p->row - 1][i]);
        p->extrapolating = 1; p->underflows++;
    }
    int a[2] = {arms[0], arms[1]};
    if ((st = arm_modes(p, a, t0, pos, released))) return st;
    for (int k = 0; k < 2; k++) if (released[k]) memcpy(start + ARM0[k], pos + ARM0[k], sizeof(double) * 6);
    memcpy(p->seg_a, start, sizeof start); memcpy(p->seg_b, end, sizeof end);
    p->seg_t = t0; p->has_seg = 1; p->seg_end = p->deadline;
    return OK;
}

static int start_chunk(Pb *p, double now) {
    p->started_once = 1;
    p->active = p->queue[0]; p->has_active = 1;
    if (--p->nq) p->queue[0] = p->queue[1];
    p->row = 0; p->deadline = now + p->period; p->has_deadline = 1;
    int st = event(p, 0, now);
    return st ? st : select_segment(p, now);
}

static int accept_late(Pb *p, double now) {
    if (!p->extrapolating || !p->nq || p->queue[0].ready > now || now >= p->deadline) return OK;
    double f = (now - p->seg_t) / (p->deadline - p->seg_t), pos[NJ], actual[NJ];
    int released[2], st;
    for (int i = 0; i < NJ; i++) pos[i] = clamp(p->seg_a[i] + f * (p->seg_b[i] - p->seg_a[i]), p->bounds[i][0], p->bounds[i][1]);
    int a[2] = {p->queue[0].arms[0], p->queue[0].arms[1]};
    if ((st = arm_modes(p, a, now, actual, released))) return st;
    for (int k = 0; k < 2; k++) if (released[k]) memcpy(pos + ARM0[k], actual + ARM0[k], sizeof(double) * 6);
    memcpy(p->seg_a, pos, sizeof pos); memcpy(p->seg_b, p->queue[0].t[0], sizeof pos);
    p->seg_t = now; p->seg_end = p->deadline; p->extrapolating = 0; p->connected = 1;
    return OK;
}

static int sample_(Pb *p, double now) {
    int st;
    if (!finite_(now) || now < p->last_time) return P_TIME;
    p->last_time = now;
    if (!p->has_active) {
        if (!p->nq) return OK;
        if (!p->has_rec && !p->has_ramp) {
            double pos[NJ]; int released[2], a[2] = {p->queue[0].arms[0], p->queue[0].arms[1]};
            if ((st = arm_modes(p, a, now, pos, released))) return st;
        }
        if (p->started_once) {
            if (!p->has_rec) {
                memcpy(p->rec_a, p->position, sizeof p->rec_a); memcpy(p->rec_b, p->queue[0].t[0], sizeof p->rec_b);
                p->rec_t = now; p->has_rec = 1;
            }
            double f = clamp((now - p->rec_t) / p->period, 0.0, 1.0);
            for (int i = 0; i < NJ; i++) p->position[i] = p->rec_a[i] + f * (p->rec_b[i] - p->rec_a[i]);
            if (now < p->rec_t + p->period) return OK;
            p->has_rec = 0;
            if ((st = start_chunk(p, p->rec_t + p->period))) return st;
        } else {
            if (!p->has_ramp) {
                if ((st = yc_ramp_init(&p->ramp, p->position, p->queue[0].t[0], p->period * p->speed, p->speed, now))) return st;
                p->has_ramp = 1;
            }
            int fin = yc_ramp_sample(&p->ramp, now, p->position);
            if (fin < 0) return -fin;
            if (!fin) return OK;
            p->has_ramp = 0;
            if ((st = start_chunk(p, now))) return st;
        }
    }
    while (now >= p->deadline) {
        double boundary = p->deadline;
        for (int i = 0; i < NJ; i++) p->position[i] = clamp(p->seg_b[i], p->bounds[i][0], p->bounds[i][1]);
        p->row++;
        if ((st = event(p, p->row, boundary))) return st;
        if (p->row == p->active.n) {
            int crossed = p->connected;
            p->has_active = 0;
            if (!crossed) return OK;  /* hold the last command; a later chunk blends in from here */
            if ((st = start_chunk(p, boundary))) return st;
        } else {
            p->deadline = boundary + p->period;
            if ((st = select_segment(p, boundary))) return st;
        }
    }
    if ((st = accept_late(p, now))) return st;
    double f = clamp((now - p->seg_t) / (p->deadline - p->seg_t), 0.0, 1.0);
    for (int i = 0; i < NJ; i++) p->position[i] = clamp(p->seg_a[i] + f * (p->seg_b[i] - p->seg_a[i]), p->bounds[i][0], p->bounds[i][1]);
    return OK;
}

/* LinearChunkPlayback.sample -> out (14) */
int yc_pb_sample(Pb *p, double now, double *out) {
    if (!p->paused) {
        int st = sample_(p, now);
        if (st) return st;
        for (int k = 0; k < 2; k++) if (p->stop_on[k]) {
            double v[6], a[6];
            stop_state(&p->stops[k], now, p->position + ARM0[k], v, a);
        }
    }
    memcpy(out, p->position, sizeof p->position);
    return OK;
}

/* lockstep world gate (the station's _hold_world without its homing / pending / lookahead checks):
   0 step, 1 idle (nothing to play), 2 stall (sampling at now needs the successor's first knot, none queued) */
int yc_pb_gate(const Pb *p, double now) {
    if (p->nq) return 0;
    if (!p->has_active) return 1;
    if (now < p->deadline) return 0;
    double a = now - p->deadline, b = p->period, mod = fmod(a, b), div = (a - mod) / b, fl;  /* Python float // */
    if (mod && ((b < 0) != (mod < 0))) div -= 1.0;
    if (div) { fl = floor(div); if (div - fl > 0.5) fl += 1.0; } else fl = copysign(0.0, a / b);
    int row = p->row + (int)fl + 1;
    return row >= p->active.n - 1 ? 2 : 0;
}

/* ---------------------------------------------------------------------------------------------------------------
   EefStateEncoder: measured 14 joints -> 20D float32 proprio on the station model (update_station_joints, then
   MuJoCo's own kinematics: site poses are final after mj_kinematics, so they equal mj_forward's). */
typedef struct { const void *m; void *d; double *qpos; const double *sxpos[2], *sxmat[2]; kin_fn kin;
                 int adr[NJ], radr[2]; double gmax; } Enc;
int yc_enc_size(void) { return (int)sizeof(Enc); }

int yc_encode(const Enc *e, const double *measured, float *out) {
    if (!all_finite(measured, NJ)) return E_INPUT;
    for (int i = 0; i < NJ; i++) {
        double v = measured[i];
        if (i == 6 || i == 13) { v = (1.0 - v) * e->gmax; e->qpos[e->radr[i == 13]] = -v; }
        e->qpos[e->adr[i]] = v;
    }
    e->kin(e->m, e->d);
    for (int k = 0; k < 2; k++) {
        const double *x = e->sxpos[k], *R = e->sxmat[k];
        float *o = out + 10 * k;
        for (int j = 0; j < 3; j++) o[j] = (float)x[j];
        for (int c = 0; c < 2; c++) for (int r = 0; r < 3; r++) o[3 + 3 * c + r] = (float)R[3 * r + c];  /* xmat[:, :2].T */
        o[9] = (float)measured[7 * k + 6];
    }
    return OK;
}
