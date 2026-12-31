use mn_math::{ForceVec, UnitVec3, Vec3};

use crate::robot::{Robot, add_scaled, dot};
use crate::{Contact, Side};

/// Un contacto durante un paso.
#[derive(Debug, Clone)]
pub(crate) struct ContactRows {
    pub contact: Contact,
    pub sides: [Side; 2],
    /// Qué pareja de formas lo da, para reconocerlo en el paso siguiente.
    pub pair: usize,
    friction: f64,
    /// La normal y dos direcciones a lo largo de la superficie.
    directions: [Vec3; 3],
    /// Los robots que lo notan. Si los dos lados son del mismo, solo el primero.
    movers: [Option<usize>; 2],
    /// Por robot y por dirección, `L⁻ᵀ` por la fila: lo que un impulso le hace al robot.
    effects: [[Vec<f64>; 3]; 2],
    /// Velocidad con que se separan los dos lados si nadie los toca.
    free: [f64; 3],
    /// Lo que le suma a la velocidad normal un impulso de uno.
    normal_response: f64,
    /// Lo que le suman a la velocidad normal los de deslizar.
    crossed_response: [f64; 2],
    /// Lo más que le suma a la de deslizar, en la dirección en que más cede.
    sliding_response: f64,
    impulse: [f64; 3],
    /// El que solo mueve la posición.
    shift: f64,
    /// Lo menos que se pueden separar para acabar el paso tocándose.
    slowest: f64,
}

/// Lo que define a un contacto nuevo.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ContactSpec {
    pub contact: Contact,
    pub sides: [Side; 2],
    pub pair: usize,
    pub friction: f64,
    /// El impulso del que se parte, en los ejes del mundo.
    pub guess: Vec3,
}

impl ContactRows {
    /// Con sitio para robots de `size` coordenadas.
    pub(crate) fn with_capacity(size: usize) -> Self {
        Self {
            contact: Contact {
                point: Vec3::ZERO,
                normal: UnitVec3::Z,
                gap: 0.0,
            },
            sides: [Side::Scenery; 2],
            pair: 0,
            friction: 0.0,
            directions: [Vec3::ZERO; 3],
            movers: [None; 2],
            effects: std::array::from_fn(|_| std::array::from_fn(|_| Vec::with_capacity(size))),
            free: [0.0; 3],
            normal_response: 0.0,
            crossed_response: [0.0; 2],
            sliding_response: 0.0,
            impulse: [0.0; 3],
            shift: 0.0,
            slowest: 0.0,
        }
    }

    /// Prepara el contacto y aplica el impulso de partida. Devuelve `false` si ninguno de los dos lados
    /// puede moverse en la dirección de la normal: entonces no hay nada que resolver.
    pub(crate) fn set(&mut self, spec: ContactSpec, robots: &mut [Robot], dt: f64) -> bool {
        let ContactSpec {
            contact,
            sides,
            pair,
            friction,
            guess,
        } = spec;
        let normal = contact.normal.get();
        let first = across(normal);
        self.contact = contact;
        self.sides = sides;
        self.pair = pair;
        self.friction = friction;
        self.directions = [normal, first, normal.cross(first)];
        self.slowest = -contact.gap / dt;
        self.shift = 0.0;
        self.free = [0.0; 3];
        self.movers = sides.map(Side::robot);
        let same = self.movers[0].is_some() && self.movers[0] == self.movers[1];

        for ((side, mover), sign) in sides.into_iter().zip(self.movers).zip([1.0, -1.0]) {
            let Side::Link { link, .. } = side else {
                continue;
            };
            let Some(robot) = mover.map(|index| &robots[index]) else {
                continue;
            };
            let merged = same && sign < 0.0;
            let effects = &mut self.effects[usize::from(sign < 0.0 && !same)];
            for (row, direction) in effects.iter_mut().zip(self.directions) {
                if !merged {
                    row.clear();
                    row.resize(robot.motion.size(), 0.0);
                }
                let push = ForceVec::at_point(direction * sign, contact.point);
                robot.dynamics.add_push(link.index(), push, row);
            }
        }
        if same {
            self.movers[1] = None;
        }
        let mut gram = [[0.0; 3]; 3];
        for (mover, effects) in self.movers.into_iter().zip(&mut self.effects) {
            let Some(robot) = mover.map(|index| &robots[index]) else {
                continue;
            };
            for (free, row) in self.free.iter_mut().zip(effects.iter_mut()) {
                *free += dot(row, &robot.motion.free);
                robot.motion.weigh(row);
            }
            for (line, a) in gram.iter_mut().zip(effects.iter()) {
                for (entry, b) in line.iter_mut().zip(effects.iter()) {
                    *entry += dot(a, b);
                }
            }
        }

        self.normal_response = gram[0][0];
        self.crossed_response = [gram[0][1], gram[0][2]];
        // El mayor valor propio de la parte de deslizar.
        let (a, b, c) = (gram[1][1], gram[2][2], gram[1][2]);
        self.sliding_response = 0.5 * (a + b) + (0.5 * (a - b)).hypot(c);
        // Una articulación que solo se mueve de lado deja aquí puro redondeo.
        if self.normal_response <= NEGLIGIBLE * (self.normal_response + a + b) {
            return false;
        }

        let start = self.directions.map(|direction| direction.dot(guess));
        self.impulse = [0.0; 3];
        let start = self.allowed(start[0].max(0.0), start[1], start[2]);
        self.push(start, robots);
        true
    }

    /// El impulso más parecido que cabe en el cono de rozamiento.
    fn allowed(&self, normal: f64, first: f64, second: f64) -> [f64; 3] {
        let (limit, size) = (self.friction * normal, first.hypot(second));
        let scale = if size > limit { limit / size } else { 1.0 };
        [normal, first * scale, second * scale]
    }

    /// Cambia el impulso por `impulse`.
    fn push(&mut self, impulse: [f64; 3], robots: &mut [Robot]) {
        for (index, new) in impulse.into_iter().enumerate() {
            let step = new - self.impulse[index];
            for (mover, effects) in self.movers.into_iter().zip(&self.effects) {
                if let Some(mover) = mover {
                    add_scaled(&mut robots[mover].motion.pushed, &effects[index], step);
                }
            }
            self.impulse[index] = new;
        }
    }

    /// Velocidad con que se separan ahora en la dirección `index`.
    fn velocity(&self, index: usize, robots: &[Robot], of: fn(&Robot) -> &[f64]) -> f64 {
        let movers = self.movers.into_iter().zip(&self.effects);
        let pushed = movers.filter_map(|(mover, effects)| {
            mover.map(|mover| dot(&effects[index], of(&robots[mover])))
        });
        self.free[index] + pushed.sum::<f64>()
    }

    /// Ajusta el impulso a lo que hacen los demás. Devuelve lo que ha cambiado la velocidad.
    pub(crate) fn sweep(&mut self, robots: &mut [Robot]) -> f64 {
        fn pushed(robot: &Robot) -> &[f64] {
            &robot.motion.pushed
        }
        let before = self.impulse;
        // Si ya se han metido uno en otro, aquí solo se les impide seguir.
        let missing = self.slowest.min(0.0) - self.velocity(0, robots, pushed);
        let normal = (before[0] + missing / self.response_when_dragged()).max(0.0);
        self.push([normal, before[1], before[2]], robots);

        let mut wanted = [0.0; 2];
        if self.friction > 0.0 && self.sliding_response > 0.0 {
            for (index, wanted) in wanted.iter_mut().enumerate() {
                let sliding = self.velocity(index + 1, robots, pushed);
                *wanted = before[index + 1] - sliding / self.sliding_response;
            }
        }
        let after = self.allowed(normal, wanted[0], wanted[1]);
        self.push(after, robots);
        let sliding = (after[1] - before[1]).hypot(after[2] - before[2]) * self.sliding_response;
        ((normal - before[0]).abs() * self.normal_response).max(sliding)
    }

    /// Lo que le suma a la velocidad normal un impulso de uno si el de deslizar crece con él, como hace
    /// mientras resbala.
    ///
    /// Si el rozamiento también separa, corregir la normal sin contar con él se pasa, y a la vuelta siguiente se
    /// pasa hacia el otro lado: a partir de cierto rozamiento no acaba nunca. Si en cambio junta, la corrección
    /// se queda corta y llega sola: no se alarga, que podría pasarse.
    fn response_when_dragged(&self) -> f64 {
        let [normal, first, second] = self.impulse;
        if normal <= 0.0 {
            return self.normal_response;
        }
        let [a, b] = self.crossed_response;
        self.normal_response + ((a * first + b * second) / normal).max(0.0)
    }

    /// Como [`sweep`](Self::sweep), para que las posiciones acaben sin meterse una en otra.
    pub(crate) fn sweep_shift(&mut self, robots: &mut [Robot]) -> f64 {
        let missing = self.slowest - self.velocity(0, robots, |robot| &robot.motion.shifted);
        let shift = (self.shift + missing / self.normal_response).max(0.0);
        let step = shift - self.shift;
        for (mover, effects) in self.movers.into_iter().zip(&self.effects) {
            if let Some(mover) = mover {
                add_scaled(&mut robots[mover].motion.shifted, &effects[0], step);
            }
        }
        self.shift = shift;
        step.abs() * self.normal_response
    }

    /// El impulso sobre el primer lado, en los ejes del mundo.
    pub(crate) fn impulse(&self) -> Vec3 {
        let [n, t, b] = self.directions;
        n * self.impulse[0] + t * self.impulse[1] + b * self.impulse[2]
    }
}

/// Si moverse en la dirección de la normal cuesta un billón de veces más que de lado, no se puede.
const NEGLIGIBLE: f64 = 1e-12;

/// Una dirección en ángulo recto con `normal`.
fn across(normal: Vec3) -> Vec3 {
    // El eje que menos se le parece.
    let axis = if normal.x.abs() < 0.6 {
        Vec3::X
    } else {
        Vec3::Y
    };
    let side = normal.cross(axis);
    side * side.norm().recip()
}
