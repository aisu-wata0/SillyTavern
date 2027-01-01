/** Small helpers to make the elements of the RPG panel */

/** Makes an element. `props` are its properties, and `dataset`, `on` and `attributes` have more than one */
export function make(tag, props = {}, ...children) {
    const { dataset = {}, on = {}, attributes = {}, ...others } = props;
    const element = Object.assign(document.createElement(tag), others);
    Object.assign(element.dataset, dataset);
    Object.entries(attributes).forEach(([name, value]) => element.setAttribute(name, value));
    Object.entries(on).forEach(([name, listener]) => element.addEventListener(name, listener));
    element.append(...children.filter(child => child !== null && child !== undefined && child !== false));
    return element;
}

export const icon = (name) => make('i', { className: `fa-solid ${name}` });

export function button(iconName, text, title, onclick, className = '') {
    const element = make('button', { type: 'button', className: `menu_button ara-button ${className}`, title, on: { click: onclick } },
        iconName ? icon(iconName) : null, text ? make('span', { textContent: text }) : null);
    if (!text) {
        element.setAttribute('aria-label', title);
    }
    return element;
}

/** A button that stays pressed, like a switch */
export function setPressed(element, isPressed) {
    element.setAttribute('aria-pressed', String(isPressed));
    element.classList.toggle('ara-pressed', isPressed);
}

/** A button that can't be used now stays focused, or else Ctrl+Z would stop working after the last undo */
export function setDisabled(element, isDisabled) {
    element.setAttribute('aria-disabled', String(isDisabled));
    element.classList.toggle('ara-disabled', isDisabled);
}
