use mn_model::Drive;

use crate::WorldError;

/// Lo que frena, pesa y mueve a una articulación. Las de deslizamiento van en newtons y metros; las de
/// giro, en newtons metro y radianes.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct JointPhysics {
    /// Rozamiento viscoso: esfuerzo por unidad de velocidad.
    pub damping: f64,
    /// Rozamiento seco: lo que hay que vencer para moverla, y lo que la frena cuando se mueve.
    pub friction: f64,
    /// Inercia del rotor vista desde la articulación: la suya por la reducción al cuadrado.
    pub reflected_inertia: f64,
    pub motor: Option<Motor>,
}

/// Motor de continua con su lazo de posición (ADR 0008).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Motor {
    /// Lo más que da, que es cuando está parado.
    pub stall_effort: f64,
    /// Velocidad a la que ya no empuja. Infinita si nunca se queda sin fuerza.
    pub free_speed: f64,
    /// Del lazo de posición: esfuerzo por unidad de error.
    pub stiffness: f64,
    /// Del lazo de posición: esfuerzo que quita por unidad de velocidad.
    pub damping: f64,
    /// Segundos que tarda en llegarle una orden. Se redondea a un número entero de pasos.
    pub delay: f64,
}

/// Lo que se le pide a un motor. Vale hasta que llega otra orden.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Command {
    /// Sin corriente: gira libre.
    #[default]
    Off,
    Effort(f64),
    Position(f64),
}

impl From<&Drive> for JointPhysics {
    /// Sin motor si al fichero le falta algo para saber cómo es.
    fn from(drive: &Drive) -> Self {
        let motor = drive.servo.and_then(|servo| {
            Some(Motor {
                stall_effort: drive.effort?,
                free_speed: drive.velocity?,
                stiffness: servo.stiffness,
                damping: servo.damping,
                delay: servo.delay,
            })
        });
        Self {
            damping: drive.damping,
            friction: drive.friction,
            reflected_inertia: drive.servo.map_or(0.0, |servo| servo.rotor_inertia),
            motor,
        }
    }
}

impl JointPhysics {
    pub(crate) fn check(&self, joint: &str) -> Result<(), WorldError> {
        let mut values = vec![
            ("damping", self.damping, self.damping >= 0.0),
            ("friction", self.friction, self.friction >= 0.0),
            (
                "reflected inertia",
                self.reflected_inertia,
                self.reflected_inertia >= 0.0,
            ),
        ];
        if let Some(motor) = self.motor {
            values.extend([
                (
                    "stall effort",
                    motor.stall_effort,
                    motor.stall_effort >= 0.0,
                ),
                ("stiffness", motor.stiffness, motor.stiffness >= 0.0),
                ("motor damping", motor.damping, motor.damping >= 0.0),
                ("delay", motor.delay, motor.delay >= 0.0),
            ]);
            // La única que puede ser infinita.
            let speed = motor.free_speed;
            if speed.is_nan() || speed <= 0.0 {
                return Err(WorldError::InvalidJoint {
                    joint: joint.to_owned(),
                    what: "free speed",
                    value: speed,
                });
            }
        }
        for (what, value, in_range) in values {
            if !in_range || !value.is_finite() {
                return Err(WorldError::InvalidJoint {
                    joint: joint.to_owned(),
                    what,
                    value,
                });
            }
        }
        Ok(())
    }
}

impl Command {
    pub(crate) fn is_finite(self) -> bool {
        match self {
            Self::Off => true,
            Self::Effort(value) | Self::Position(value) => value.is_finite(),
        }
    }
}

/// Esfuerzo que baja con la velocidad: `at_rest - slope * velocidad`, con `slope` nunca negativo.
#[derive(Debug, Clone, Copy)]
struct Line {
    at_rest: f64,
    slope: f64,
}

/// Lo que hace una articulación en un paso, según la velocidad con que lo acabe.
#[derive(Debug, Clone, Copy)]
pub(crate) struct JointLaw {
    /// Lo que querría dar el motor, y su esfuerzo máximo con la velocidad a la que se acaba.
    motor: Option<(Line, f64, f64)>,
    friction: f64,
    /// Velocidades que la llevan justo a cada tope al acabar el paso.
    to_lower: f64,
    to_upper: f64,
}

/// Cómo acaba una articulación un paso.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Outcome {
    pub velocity: f64,
    pub motor_effort: f64,
}

impl JointLaw {
    pub(crate) fn new(
        physics: &JointPhysics,
        command: Command,
        (lower, upper): (f64, f64),
        position: f64,
        dt: f64,
    ) -> Self {
        let motor = physics.motor.and_then(|motor| {
            let wanted = match command {
                Command::Off => return None,
                Command::Effort(effort) => Line {
                    at_rest: effort,
                    slope: 0.0,
                },
                // Con la posición y la velocidad del final del paso.
                Command::Position(target) => Line {
                    at_rest: motor.stiffness * (target - position),
                    slope: motor.stiffness * dt + motor.damping,
                },
            };
            Some((wanted, motor.stall_effort, motor.free_speed))
        });
        Self {
            motor,
            friction: physics.friction,
            to_lower: (lower - position) / dt,
            to_upper: (upper - position) / dt,
        }
    }

    /// Si no hace nada, a ninguna velocidad.
    pub(crate) fn is_idle(&self) -> bool {
        self.motor.is_none()
            && self.friction == 0.0
            && self.to_lower == f64::NEG_INFINITY
            && self.to_upper == f64::INFINITY
    }

    /// La única velocidad que cumple la ley, si sin ella acabaría a `free` y cada unidad de esfuerzo le
    /// suma `response` en el paso.
    ///
    /// Un esfuerzo mayor da siempre una velocidad mayor. Por eso el mínimo y el máximo de varios
    /// esfuerzos dan el mínimo y el máximo de sus velocidades, y no hay que buscar en qué tramo se está.
    pub(crate) fn solve(&self, free: f64, response: f64) -> Outcome {
        let with_motor = |extra: f64| {
            let Some((wanted, stall, free_speed)) = self.motor else {
                return free + response * extra;
            };
            let end = |line: Line| {
                (free + response * (line.at_rest + extra)) / (1.0 + response * line.slope)
            };
            let flat = |at_rest| {
                end(Line {
                    at_rest,
                    slope: 0.0,
                })
            };
            let edge = |at_rest| {
                end(Line {
                    at_rest,
                    slope: stall / free_speed,
                })
                .max(flat(-stall))
                .min(flat(stall))
            };
            // Sin `clamp`, que con un NaN hace caer el programa: aquí tiene que seguir hasta ser un error.
            end(wanted).max(edge(-stall)).min(edge(stall))
        };
        let velocity = if self.friction == 0.0 {
            with_motor(0.0)
        } else {
            // Se queda quieta si ni empujando a favor ni en contra pasa de cero.
            with_motor(self.friction)
                .min(0.0)
                .max(with_motor(-self.friction))
        }
        // Fuera del recorrido no se le da velocidad para volver: de eso se encarga `within`.
        .max(self.to_lower.min(0.0))
        .min(self.to_upper.max(0.0));
        Outcome {
            velocity,
            motor_effort: self.motor_effort(velocity),
        }
    }

    /// Lo más parecido a `velocity` que acaba el paso dentro del recorrido.
    pub(crate) fn within(&self, velocity: f64) -> f64 {
        velocity.max(self.to_lower).min(self.to_upper)
    }

    fn motor_effort(&self, velocity: f64) -> f64 {
        self.motor.map_or(0.0, |(wanted, stall, free_speed)| {
            let used = velocity / free_speed;
            let lowest = -stall * (1.0 + used).clamp(-1.0, 1.0);
            let highest = stall * (1.0 - used).clamp(-1.0, 1.0);
            (wanted.at_rest - wanted.slope * velocity).clamp(lowest, highest)
        })
    }
}
