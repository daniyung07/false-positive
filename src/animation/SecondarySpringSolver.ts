/**
 * Zero-allocation 2nd-order harmonic spring solvers for AAA physical motion:
 *  - 3-axis camera & viewmodel weapon recoil springs (snappy impulse + critically damped settle)
 *  - 3rd-person weapon socket kickback & muzzle climb
 *  - High-silhouette secondary kit dangle (Marcus whip antenna, Clara IV bag, Leo quiver fletching)
 *  - Landing knee/pelvis/camera compression & directional AI hit-flinch springs
 */
export class Spring1D {
  public value = 0;
  public velocity = 0;
  public target = 0;
  public stiffness: number;
  public damping: number;

  constructor(stiffness = 180, damping = 22) {
    this.stiffness = stiffness;
    this.damping = damping;
  }

  public impulse(deltaVel: number): void {
    this.velocity += deltaVel;
  }

  public kick(deltaValue: number, deltaVel = 0): void {
    this.value += deltaValue;
    this.velocity += deltaVel;
  }

  public reset(val = 0): void {
    this.value = val;
    this.target = val;
    this.velocity = 0;
  }

  public update(dt: number): number {
    const safeDt = dt > 0.05 ? 0.05 : dt < 0 ? 0 : dt;
    if (safeDt <= 0) return this.value;
    // Semi-implicit Euler in 2 substeps for unconditional stability even at 30–45 FPS
    const sub = safeDt * 0.5;
    for (let i = 0; i < 2; i++) {
      const accel = (this.target - this.value) * this.stiffness - this.velocity * this.damping;
      this.velocity += accel * sub;
      this.value += this.velocity * sub;
    }
    if (Math.abs(this.value - this.target) < 1e-5 && Math.abs(this.velocity) < 1e-5) {
      this.value = this.target;
      this.velocity = 0;
    }
    return this.value;
  }
}

export class Spring3D {
  public readonly x: Spring1D;
  public readonly y: Spring1D;
  public readonly z: Spring1D;

  constructor(stiffness = 180, damping = 22) {
    this.x = new Spring1D(stiffness, damping);
    this.y = new Spring1D(stiffness, damping);
    this.z = new Spring1D(stiffness, damping);
  }

  public setParams(stiffness: number, damping: number): void {
    this.x.stiffness = stiffness;
    this.x.damping = damping;
    this.y.stiffness = stiffness;
    this.y.damping = damping;
    this.z.stiffness = stiffness;
    this.z.damping = damping;
  }

  public setTarget(tx: number, ty: number, tz: number): void {
    this.x.target = tx;
    this.y.target = ty;
    this.z.target = tz;
  }

  public impulse(vx: number, vy: number, vz: number): void {
    this.x.impulse(vx);
    this.y.impulse(vy);
    this.z.impulse(vz);
  }

  public kick(dx: number, dy: number, dz: number, vx = 0, vy = 0, vz = 0): void {
    this.x.kick(dx, vx);
    this.y.kick(dy, vy);
    this.z.kick(dz, vz);
  }

  public reset(): void {
    this.x.reset(0);
    this.y.reset(0);
    this.z.reset(0);
  }

  public update(dt: number): void {
    this.x.update(dt);
    this.y.update(dt);
    this.z.update(dt);
  }
}
