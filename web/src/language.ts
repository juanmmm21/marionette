import { TEXTS, type Language } from './texts';

/** La misma clave que usa mrtz.app, donde vive la página: quien ya eligió idioma allí no lo elige dos veces. */
const CHOICE = 'mrtz-lang';

function isLanguage(value: string | null | undefined): value is Language {
  return value !== null && value !== undefined && Object.hasOwn(TEXTS, value);
}

/** El idioma elegido o, si no hay, el primero de los del navegador que hable la página. */
export function pickLanguage(chosen: string | null, preferred: readonly string[]): Language {
  if (isLanguage(chosen)) return chosen;
  return preferred.map((tag) => tag.toLowerCase().split('-')[0]).find(isLanguage) ?? 'en';
}

export function readLanguage(): Language {
  let chosen: string | null = null;
  try {
    chosen = localStorage.getItem(CHOICE);
  } catch (error) {
    console.warn('Sin almacenamiento: manda el idioma del navegador.', error);
  }
  return pickLanguage(chosen, navigator.languages);
}

export function keepLanguage(language: Language): void {
  try {
    localStorage.setItem(CHOICE, language);
  } catch (error) {
    console.warn('Sin almacenamiento: el idioma vale para esta visita.', error);
  }
}
