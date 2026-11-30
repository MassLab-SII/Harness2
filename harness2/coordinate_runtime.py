"""Coordinate adapter injected only into the owned remote GUI execution process."""
import inspect


def install_image_coordinates(gui, image_width, image_height):
    import functools
    import inspect
    import math
    from collections import namedtuple
    from numbers import Real

    scale_x, scale_y = 1920 / image_width, 1080 / image_height
    active = [0]
    Point = namedtuple('Point', 'x y')
    Size = namedtuple('Size', 'width height')
    Box = namedtuple('Box', 'left top width height')

    def scale(value, factor):
        if value is None: return None
        if not isinstance(value, Real) or isinstance(value, bool) or not math.isfinite(value):
            raise ValueError('GUI coordinates must be finite numbers')
        return int(value * factor)

    # PyAutoGUI returns integer pixels; keep that type in image coordinates.
    def point(value):
        if value is None: return None
        return Point(int(value[0] / scale_x), int(value[1] / scale_y))

    def box(value):
        if value is None: return None
        return Box(int(value[0]/scale_x), int(value[1]/scale_y), int(value[2]/scale_x), int(value[3]/scale_y))

    def wrap(name, coordinate_names=(), result_kind=None):
        original = getattr(gui, name, None)
        if original is None: return
        signature = inspect.signature(original)
        @functools.wraps(original)
        def mapped(*args, **kwargs):
            if active[0]: return original(*args, **kwargs)
            bound = signature.bind(*args, **kwargs)
            values = bound.arguments
            image_filename = values.get('imageFilename') if result_kind == 'image' else None
            if image_filename is not None:
                # Save the image after presentation scaling, so reading the
                # saved file and using the return value share one coordinate system.
                values['imageFilename'] = None
            # Preserve the input forms accepted by _normalizeXYArgs: a point,
            # a box whose center is used, or a desktop-template filename.
            xname = next((n for n in ('x', 'xOffset') if n in values), None)
            yname = 'yOffset' if xname == 'xOffset' else 'y'
            pointer_target = name in ('click', 'doubleClick', 'tripleClick', 'rightClick',
                'middleClick', 'moveTo', 'dragTo', 'mouseDown', 'mouseUp', 'onScreen')
            converted_x = False
            if xname and isinstance(values[xname], (list, tuple)):
                pair = values[xname]
                if values.get(yname) is not None:
                    raise ValueError('ambiguous GUI coordinate pair')
                if len(pair) == 2:
                    values[xname], values[yname] = pair
                elif len(pair) == 4 and pointer_target:
                    values[xname] = tuple(scale(v, s) for v, s in
                        zip(pair, (scale_x, scale_y, scale_x, scale_y)))
                    converted_x = True
                else:
                    raise ValueError('ambiguous GUI coordinate pair')
            elif xname and isinstance(values[xname], str) and pointer_target:
                # The original pointer function resolves this filename while
                # active is set, so nested locate calls retain desktop pixels.
                converted_x = True
            for param in coordinate_names:
                if param in values and not (param == xname and converted_x):
                    values[param] = scale(values[param], scale_y if param in ('y', 'yOffset') else scale_x)
            if name in ('moveRel', 'move', 'dragRel', 'drag'):
                # A missing relative axis is zero displacement, not the current
                # absolute position used by _normalizeXYArgs(None, ...).
                for param in ('xOffset', 'yOffset'):
                    if values.get(param) is None:
                        values[param] = 0
            # locateOnScreen/locateCenterOnScreen expose (*args, **kwargs), so
            # inspect.bind stores region inside the VAR_KEYWORD mapping.
            region_values = values
            if 'region' not in values:
                for parameter in signature.parameters.values():
                    if parameter.kind == inspect.Parameter.VAR_KEYWORD:
                        region_values = values.get(parameter.name, {})
                        break
            region = region_values.get('region')
            region_size = None
            if region is not None:
                if not isinstance(region, (tuple, list)) or len(region) != 4:
                    raise ValueError('GUI region must be (left, top, width, height)')
                region_size = (region[2], region[3])
                region_values['region'] = tuple(scale(v, s) for v, s in zip(region, (scale_x, scale_y, scale_x, scale_y)))
            active[0] += 1
            try:
                result = original(*bound.args, **bound.kwargs)
            finally:
                active[0] -= 1
            if result_kind == 'point': return point(result)
            if result_kind == 'box': return box(result)
            if result_kind == 'size': return Size(image_width, image_height)
            if result_kind == 'image':
                from PIL import Image
                result = result.resize(region_size or (image_width, image_height), Image.Resampling.LANCZOS)
                if image_filename is not None:
                    result.save(image_filename)
                return result
            return result
        setattr(gui, name, mapped)

    for name in ('click', 'doubleClick', 'tripleClick', 'rightClick', 'middleClick',
                 'moveTo', 'dragTo', 'mouseDown', 'mouseUp', 'scroll', 'hscroll', 'vscroll',
                 'onScreen', 'pixel', 'pixelMatchesColor'):
        wrap(name, ('x', 'y'))
    for name in ('moveRel', 'dragRel', 'move', 'drag'):
        wrap(name, ('xOffset', 'yOffset'))
    wrap('position', ('x', 'y'), 'point')
    wrap('size', result_kind='size')
    wrap('resolution', result_kind='size')
    wrap('screenshot', result_kind='image')
    wrap('locateCenterOnScreen', result_kind='point')
    wrap('locateOnScreen', result_kind='box')


def prelude(width, height):
    # The same adapter is installed at both resolutions; the 1080p scale is 1.
    return inspect.getsource(install_image_coordinates) + f'\ninstall_image_coordinates(pyautogui, {width}, {height})\n'
